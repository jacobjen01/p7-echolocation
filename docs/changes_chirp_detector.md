# What changed in the project, and why

These changes add **chirp detection** to the project: first an offline
Python tool for our recordings, then a real-time C++ ROS 2 node that detects
the pings of all 7 microphones live. To make that possible, a few existing
parts (Dockerfile, interfaces, `multi_recorder`) had to change. This document
lists **every** change, the reason for it, and what it means for you.

Commits on branch `windowing` (oldest first):

| Commit | Content |
|---|---|
| `52673d9` | Static detection of chirp: new Python package `p7_ping_detector` |
| `c965ce8` | Remove committed `.pyc` files, ignore `__pycache__` |
| `a5060b2` | `p7_interfaces`: new `GetAudio` service and `Ping*` messages, extended `MicRecording` |
| `8fa0dfd` | `p7_recorder`: 5 s ring buffer, `get_audio` service, ping timer, `replay_recorder` |
| `6dea6c1` | `p7_ping_detector`: two bug fixes, template export for C++ |
| `9e771d5` | New C++ package `p7_chirp_detector`; FFTW in the Docker image |
| `aa20137` | Documentation and `CLAUDE.md` |

---

## Quick summary: what you have to do

1. **Rebuild the Docker image once**, on the laptops and on the Jetson,
   because the C++ node needs the FFTW library:
   ```bash
   docker compose build && docker compose up -d
   ```
2. **Build inside the container** (never on the host, see "Build rule" below):
   ```bash
   colcon build --symlink-install && source install/setup.bash
   ```
3. **Note the behaviour changes:**
   - `multi_recorder` now **beeps every second by itself** (`ping_period_s: 1.0` in
     `mics.yaml`). Set it to `0.0` to switch that off.
   - The parameter `deque_size` is gone; it is now `buffer_seconds` (default 5 s).
   - `MicRecording` messages have extra fields. Old code that only reads
     `mic_id`, `serial` and `data` (like `audio_plotter`) works unchanged.

---

## 1. Overview: before and after

**Before:** `multi_recorder` kept the last 0.43 s of audio per mic. One call to
`/get_recording` fired one ping and returned 75 ms of audio, which was enough
for `audio_plotter` to look at one ping, but not for continuous detection.

**After:**

```
AudioMoths ──► multi_recorder ◄── /get_audio every 20 ms ── chirp_detector ──► /ping/detection
               5 s ring buffer                                (C++)              /ping/echo
               beeps every 1 s ──► /ping/trigger                                 /ping/event ──► fusion (later)
```

- `multi_recorder` records **continuously** into a 5 s buffer per mic and
  pings once per second.
- `chirp_detector` keeps asking for the **new** audio (every 20 ms), finds the
  ping in every mic, and publishes the results on topics for the next node
  (fusion with the LiDAR).
- `replay_recorder` replaces `multi_recorder` when there is no hardware: it
  plays WAV files through the same service, so everything can be tested on a laptop.
- `/get_recording` + `audio_plotter` still work exactly as before.

---

## 2. Dockerfile

**What:** two packages added to the `apt-get install` list:
```dockerfile
    libfftw3-dev \
    pkg-config \
```

**Why:**
- `libfftw3-dev` is **FFTW**, a fast and widely used FFT library. The C++
  detector does its matched filter with FFTs (about 2.7 million samples per
  second for 7 mics), and that needs a fast FFT. The image didn't have one.
- `pkg-config` lets CMake find FFTW.

**For you:** rebuild the image once (`docker compose build`). Without it, the
C++ package fails to build with "fftw3 not found". Nothing else in the image
changed.

---

## 3. `p7_interfaces` (messages and services)

| File | Change |
|---|---|
| `msg/MicRecording.msg` | **extended** with 5 fields |
| `srv/GetAudio.srv` | **new**: streaming audio service |
| `msg/PingDetection.msg` | **new**: one detected ping on one mic |
| `msg/PingEcho.msg` | **new**: audio right after a ping (for echoes / ML) |
| `msg/PingEvent.msg` | **new**: all mics' detections of one ping |
| `msg/PingTrigger.msg` | **new**: "the speaker was pulsed now" |
| `CMakeLists.txt`, `package.xml` | register the new files; add dependency `builtin_interfaces` (needed for the time field) |
| `srv/GetRecording.srv` | **unchanged** |

### `MicRecording.msg`: new fields

```
string mic_id                  # (old)
string serial                  # (old)
uint32 sample_rate             # NEW: 384000
uint64 first_sample_index      # NEW: which sample number data[0] is
builtin_interfaces/Time stamp  # NEW: when data[0] was recorded
bool gap                       # NEW: audio is missing just before data[0]
uint64 newest_sample_index     # NEW: how much audio the recorder has
int16[] data                   # (old)
```

**Why:** to process audio continuously, the detector must know *where* in the
stream each piece belongs (so nothing is lost or duplicated), *when* it was
recorded (to give each ping a time for the LiDAR), and *whether* something is
missing. A separate `MicChunk` message was considered, but extending the
existing one keeps one type for both services and keeps `audio_plotter` working.

**For you:** code that only uses `mic_id`, `serial` and `data` doesn't change.

### `GetAudio.srv`: why a new service instead of changing `GetRecording`

`GetRecording` means "fire one ping and give me 75 ms around it".
The detector needs something different: "give me all new audio since sample X,
without pinging". Changing `GetRecording` would have broken `audio_plotter`,
so it got its own service:

```
string[] mic_ids               # which mics (empty = all)
uint64[] from_sample_index     # per mic: continue from here (0 = start with the newest)
uint32   max_samples           # at most this much per mic per call
---
bool success
string message
MicRecording[] chunks
```

### Why the mic ID is a `string`

`mics.yaml` and `MicRecording` already used names like `"mic0"`. Keeping
strings means the fusion node can look up a mic's position by name directly.

### Why `quality_flags` is `uint16`

There are 9 quality flags (low SNR, clipped, …, after gap), so they don't fit
into 8 bits. Each flag is a named constant in `PingDetection.msg`
(e.g. `FLAG_CLIPPED = 4`).

---

## 4. `p7_recorder`

### 4.1 New file `audio_buffer.py`: ring buffer per mic

**What:** a ring buffer that keeps the last **5 s** of audio per mic (instead of
the old `deque(maxlen=40)` = 0.43 s). For every block it also stores when it
was recorded and whether the driver lost samples before it. Thread-safe, and
contains no ROS code, so it has its own unit tests.

**Why:**
- The detector reads continuously. If it is briefly slow, the audio must still
  be there when it asks again: 5 s gives plenty of margin.
- Positions are counted from the start of the stream ("sample number"), so a
  caller can always ask "from sample X on".
- 5 s × 384 kHz × 2 bytes = 3.8 MB per mic, which is no problem for memory.

### 4.2 New file `audio_service.py`: the `get_audio` answer

**What:** the code that answers a `GetAudio` request, shared by
`multi_recorder` and `replay_recorder`.

**Why:**
- **Shared** so that the replay node behaves *exactly* like the real recorder.
  Tests on the laptop are then meaningful for the Jetson.
- **Fast:** the samples are copied into the message with
  `array.array('h', data.tobytes())`. Assigning a numpy array directly (what
  the old code did) makes ROS check every sample one by one. We measured it:
  for 7 mics at 50 calls/s that would take **42% of a laptop CPU core**,
  compared with **0.2%** now.

### 4.3 `mic_stream.py`

| Change | Why |
|---|---|
| uses the ring buffer instead of the deque | see 4.1 |
| `deque_size` → `buffer_seconds` | the buffer length is now given in seconds |
| the audio callback only copies data and notes the time; **no logging** | the callback runs on the audio driver's thread. Logging there can block it, and then the driver drops samples. Problems are now counted and logged every 5 s by `multi_recorder` |
| each block gets a **timestamp** | wall-clock time minus PortAudio's estimate of how long ago the block was recorded: needed to give pings a time for the LiDAR |
| driver **overflows** are marked | so the detector knows audio is missing and can restart cleanly |
| `sample_counter` and `get_window()` still exist | the snapshot service keeps working unchanged |

### 4.4 `multi_recorder.py`

| Change | Why |
|---|---|
| new service **`get_audio`** | continuous audio for the detector (section 3) |
| `get_recording` still works the same | `audio_plotter` keeps working |
| each service in its **own callback group** + `MultiThreadedExecutor` | `get_recording` waits up to 75 ms for audio. With one thread, it would block the detector's `get_audio` calls during that time |
| new **ping timer**: pulses GPIO 33 every `ping_period_s` | with streaming, nobody calls `get_recording` anymore, so something has to make the speaker beep about once per second. The timer lives in `multi_recorder` because it already controls pin 33 (two programs on one pin can conflict) |
| new topic **`/ping/trigger`** | announces every pulse with its time and each mic's sample counter. Only for checking ("pin pulsed, but mic3 heard nothing"); the detector doesn't need it |
| `Jetson.GPIO` is imported **only when a ping is fired** | so the code can run on a laptop (no Jetson.GPIO there), e.g. for `replay_recorder` and the tests |
| new parameters `buffer_seconds`, `max_samples`, `ping_period_s`, `gpio_pin` | configurable instead of hard-coded |
| driver problems are logged every 5 s | moved out of the audio callback (see 4.3) |

### 4.5 `config/mics.yaml`

```yaml
    buffer_seconds: 5.0        # was: deque_size: 40
    max_samples: 38400         # 0.1 s per mic per get_audio call
    ping_period_s: 1.0         # beep every second; 0.0 = off
    gpio_pin: 33
```
**Note:** with `ping_period_s: 1.0` the speaker now beeps every second as soon
as `multi_recorder` runs. Calling `get_recording` with `play_sound: true` adds
an extra beep.

### 4.6 New node `replay_recorder.py`

**What:** offers the same `get_audio` service as `multi_recorder`, but feeds WAV
files into the ring buffers in real time (or faster with `rate`). One WAV per
mic, or the same WAV for all mics.

**Why:** to develop and test the detector **without AudioMoths or a Jetson**.
Because it uses the same buffer and service code, the detector can't tell the
difference. With `start_on_first_request: true` (default), sample 0 of the
stream is sample 0 of the WAV, so results can be compared 1:1 with the
offline Python tool.

### 4.7 Other files in `p7_recorder`

| File | Change |
|---|---|
| `setup.py` | entry point `replay_recorder` added |
| `package.xml` | dependencies `p7_interfaces`, `builtin_interfaces`, `python3-scipy` added (they were used but not listed) |
| `test/test_audio_buffer.py` | **new**: 9 tests for the ring buffer (wrap-around, gaps, overflows, cursor) |

**Not changed:** `audio_plotter.py`, `play.py`, `publishing_recorder.py`, `recorder.py`.
(`recorder.py`, the old single-mic node, already stopped working when
`GetRecording` was changed on the `mic_data_collect` branch.)

---

## 5. New package `p7_ping_detector` (Python, offline)

**What:** a tool that finds every ping in WAV files and writes a CSV with the
position, quality and timing of every ping, plus plots of each processing step.
It also builds the **template** (an average of many clean pings) that the
detection compares against.

**Why:** to develop and understand the detection method on our recorded data
first, before writing the real-time version. It is now the **reference**: the
C++ node must give the same results.

Changes after the first version (commit `6dea6c1`):
- **Two bugs fixed**, both found when comparing with the C++ version:
  1. **Clipping check:** it sometimes looked at the wrong audio (up to 0.7 s
     earlier) when a ping was found near the end of a processing block.
  2. **PSLR:** with small blocks it was measured on a cut-off window.
     The detector now waits 11 ms (instead of 6 ms) before deciding a ping.
  Both are now tested: results are identical for every block size.
- **`export-template`** writes the template as `ping_template_v1.yaml` for
  C++, with the filter coefficients included, so C++ doesn't have to design
  filters and gives exactly the same numbers.

Details: [ping_detector.md](ping_detector.md).

---

## 6. New package `p7_chirp_detector` (C++, real time)

**What:** the ROS 2 node `chirp_detector`. It asks `get_audio` for new audio
every 20 ms, runs one detector per mic, and publishes `/ping/detection`,
`/ping/echo` and `/ping/event`. Also included: the offline tool `detect_wav`
(WAV → CSV, for testing and speed measurements), a script that compares C++
with Python, launch files for replay and live, and unit tests.

**Why C++:** 7 mics × 384 000 samples per second must be processed in real
time on the Jetson, with CPU to spare. Measured on a laptop: 7 mics need
**6.7% of one CPU core** (the whole node about 10%).

**Validated:** on all recordings it finds exactly the same pings, with the same
values, as the Python tool, both offline and through the full ROS chain (replay →
service → node).

How it works, all topics and fields, and commands:
[`src/p7_chirp_detector/README.md`](../src/p7_chirp_detector/README.md) and
[chirp_detector.md](chirp_detector.md).

---

## 7. Repository housekeeping

| Change | Why |
|---|---|
| `.gitignore`: `results/` | output of the tools; it can always be regenerated |
| `.gitignore`: `__pycache__/`, `*.pyc` | these are compiled Python files that change every time the code runs. 16 of them had been committed by accident; they were removed from git (not from disk) |
| `docs/ping_detector.md` | design of the Python detector and what our recordings show |
| `docs/chirp_detector.md` | design, validation and Jetson checklist of the C++ node |
| `docs/changes_chirp_detector.md` | this file |
| `CLAUDE.md` | project notes for the AI coding assistant |

---

## 8. Design decision: "pull" (service) instead of "push" (topic)

The detector **asks** `multi_recorder` for audio (service) instead of
`multi_recorder` **sending** it (topic). Why that is fine:

- **Speed:** measured with 7 mics: one request + answer takes about 1 ms for
  115 kB of audio. Asking every 20 ms adds at most 20 ms of delay, which
  doesn't matter at 1 ping per second.
- **No silent loss:** if the detector is slow, the audio waits in the 5 s
  buffer and the detector catches up. With a topic, a slow listener would
  silently lose messages.
- **Downside:** a service can't be recorded with `ros2 bag`. That's why the
  detector publishes the audio around each ping on the `/ping/echo` topic,
  which *can* be recorded together with the LiDAR for ML training data.

---

## 9. Build rule (important for everyone)

**Only run `colcon build` inside the Docker container, never on the host.**
The repo folder is shared between the host and the container. A build on the
host writes host paths (like `/home/<name>/...`) into `build/` and
`install/`, and the container can't use them. The container also sources
`install/setup.bash` every time a shell opens, so a host build breaks every
shell in it.

Also note: the container runs as root, so files it creates (e.g. `build/`,
`results/`) belong to root on the host. Edit code and use git on the host;
build and run ROS in the container.
