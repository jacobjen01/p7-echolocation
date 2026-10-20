# Real-time chirp detector (C++ ROS 2 node)

Status (2026-10-13): **implemented, and validated with replayed WAV files on a
laptop.** Not yet run with the real AudioMoths or on the Jetson: see the
checklist in section 9.

The offline Python detector ([ping_detector.md](ping_detector.md)) stays the
**reference**: it builds the template, makes the plots, and is the yardstick
the C++ node is checked against.

## 1. Overview

```
7 x AudioMoth ──USB──► multi_recorder ◄── GetAudio every 20 ms ── chirp_detector ──► ping/detection
                       ring buffer per mic       (pull)           one detector       ping/echo
                       GPIO ping timer ──► ping/trigger            per mic (C++)     ping/event ──► fusion with LiDAR (later)

replay_recorder: the same GetAudio service, fed from WAV files (tests without hardware)
```

| Package | Language | What is in it |
|---|---|---|
| `p7_interfaces` | msg/srv | `GetAudio`, `GetRecording`, `MicRecording`, `PingDetection`, `PingEcho`, `PingEvent`, `PingTrigger` |
| `p7_recorder` | Python | `multi_recorder` (AudioMoths), `replay_recorder` (WAVs), the shared ring buffer and service code |
| `p7_chirp_detector` | C++ | detection library (no ROS), the `chirp_detector` node, the offline tool `detect_wav`, `compare_detections.py`, launch files |
| `p7_ping_detector` | Python | reference detector; **its `config/ping_detector.yaml` and template are used by the C++ node too** |

**Self-synchronisation:** each microphone has its own clock, so every mic gets
its own detector. The detected direct-path arrival is that mic's time zero
for the ping; echo times are measured from it.

## 2. Interfaces (`p7_interfaces`)

**`MicRecording.msg`**: audio of one mic: `mic_id`, `serial`, `sample_rate`,
`first_sample_index` (stream position of `data[0]`; 0 = first sample since
the recorder started), `stamp` (estimated capture time of `data[0]`),
`gap` (samples are missing just before `data[0]`), `newest_sample_index`
(how much the recorder has; the difference to your cursor = how far behind
you are), `data` (int16).

**`GetAudio.srv`**: streaming read, used by the detector:
```
string[] mic_ids               # empty = all
uint64[] from_sample_index     # per mic: continue from here; 0 = start from the newest data
uint32   max_samples           # cap per mic per call (0 = the recorder's default, 0.1 s)
---
bool success
string message
MicRecording[] chunks          # one per mic, in request order
```
How it behaves:
- The caller keeps one **cursor** per mic: next `from_sample_index` =
  `first_sample_index + len(data)`. No sample is lost or delivered twice.
- `0` means "no cursor yet": you get the newest `max_samples`. For a
  recorder that just started, that is everything from sample 0.
- If the cursor's data was already overwritten (you were more than 5 s
  behind), or the cursor is ahead of the recorder (it was restarted), you get
  `gap = true` and the newest data.
- A chunk never spans a driver overflow. It stops just before it, and the
  next chunk starts there with `gap = true`.
- Asking twice with the same cursor gives the same audio, so retrying after a
  timeout is safe.

**`GetRecording.srv`** (unchanged for callers): fire one ping and return a
75 ms window per mic. `audio_plotter` uses it. Its `MicRecording`s now carry
the extra fields too.

**`PingDetection.msg`** (`ping/detection`, one per mic per ping): `header`
(stamp = ROS time of the ping onset; `frame_id` = mic), `ping_id`,
`mic_id`, `sample_pos` (sub-sample onset in this mic's stream), `snr_db`,
`match`, `pslr_db`, `clipped`, `interval_ms`, `missed_before`,
`quality_flags`. The flag bits are constants in the message:

| Constant | Bit | Meaning |
|---|---|---|
| `FLAG_LOW_SNR` | 1 | less than 25 dB above the noise floor |
| `FLAG_LOW_MATCH` | 2 | shape differs from the template (match < 0.5) |
| `FLAG_CLIPPED` | 4 | raw samples at full scale near the ping |
| `FLAG_LOW_PSLR` | 8 | something nearly as strong right after the peak |
| `FLAG_NEAR_EDGE` | 16 | ping cut off at the start/end of the stream |
| `FLAG_MISSED_BEFORE` | 32 | interval ≈ n periods: n−1 pings missed |
| `FLAG_INTERVAL_SHORT` / `_LONG` | 64 / 128 | interval more than 5 ms off 1 s |
| `FLAG_AFTER_GAP` | 256 | first ping after missing audio (detector was restarted) |

**`PingEcho.msg`** (`ping/echo`, one per mic per ping): `raw` (int16, from
the ping onset) and `envelope` (float32, matched-filter envelope from the
direct-path peak), by default 0–30 ms (11 520 samples, about 5 m of range).
**Index i = a delay of i / 384 000 s after the direct path**, so an echo
arriving 9.8 ms after the direct path is at i ≈ 3760. `envelope / noise_floor`
is the SNR (linear). This is the input for echo detection and the ML
training data, and since it is a topic, it can be recorded with `ros2 bag`
together with the LiDAR.

**`PingEvent.msg`** (`ping/event`, one per physical ping): the detections of
all mics that heard it, in mic order.

**`PingTrigger.msg`** (`ping/trigger`): published by `multi_recorder` every
time it pulses the speaker, with each mic's sample counter at that moment.
For checking only (e.g. "the pin was pulsed, but mic3 heard nothing"); the
detector does not use it.

## 3. `multi_recorder` (what changed)

- **Ring buffer per mic** (`audio_buffer.py`, `buffer_seconds: 5.0`) instead
  of the 0.43 s deque. Each block stores when its first sample was captured
  and whether samples were lost before it.
- **Audio callback = copy only.** It notes the time and the driver status, but
  doesn't log and doesn't call ROS (that can block the audio thread and lose
  samples). Overflows are counted and logged every 5 s by a timer.
- **Timestamps:** wall time at the callback minus PortAudio's own estimate of
  how long ago the block's first sample was captured (its "ADC time").
- **Two services, each in its own callback group, plus a
  MultiThreadedExecutor.** The snapshot service waits up to 75 ms for audio,
  and this way it doesn't hold up the streaming service.
- **Ping timer** (`ping_period_s: 1.0` in `config/mics.yaml`; 0 = off).
  It pulses GPIO 33 and publishes `ping/trigger`. `get_recording` with
  `play_sound: true` still pings as before (an extra ping when the timer is on).
- **`Jetson.GPIO` is imported only when a ping is fired.**
- **Fast message filling.** Copying the int16 samples into the message as an
  `array.array` costs 0.004 ms per mic per call. Assigning a numpy array
  (what the code did before) costs 1.2 ms, which would be 42% of a laptop core
  for 7 mics at 50 calls/s.

## 4. `replay_recorder`: testing without hardware

Serves `get_audio` from WAV files, using the same ring buffer and service code
as `multi_recorder`, and feeds blocks in real time (`rate: 2.0` = twice as
fast). Parameters: `mic_ids`, `wav_files` (one per mic, or one for all),
`start_on_first_request` (default true: stream sample 0 = WAV sample 0, so
results compare 1:1 with Python), `loop`, `rate`, `delays_ms` (per mic,
simulates different arrival times), `stamp_jitter_ms` (tests the clock fit).

## 5. The `chirp_detector` node

**Threading, in simple words.** The ROS executor (one thread) does only two
small things: every 20 ms it sends one request (never two at once), and when
the answer comes it puts the audio in a queue. It never waits and never
computes. One **worker thread** takes audio from the queue, runs the detectors
and publishes. If no answer arrives within 500 ms, the request is dropped and
sent again. If the recorder reports it has more audio waiting, the next
request goes out at once so the detector catches up.

**Per mic, the same steps as Python** (`ping_detector.cpp` is a line-by-line
port of `detect.py`; filter, template and thresholds come from the same
files):
- **Filter:** the biquad filter coefficients are read from the template file,
  so C++ doesn't design filters.
- **Matched filter with overlap-save (FFTW):** the stream is cut into blocks
  of 8192 samples that overlap by one template length. Each block gives 6081
  finished outputs with one FFT and one inverse FFT, and consecutive blocks
  join seamlessly.
- **Noise floor, threshold crossing + 6 ms search, match gate, parabola,
  quality checks:** exactly as in Python.

**Time stamps (clock fit).** Every audio chunk comes with
(`first_sample_index`, `stamp`). Single stamps jitter by milliseconds, so the
node fits a straight line *time = a + b × sample_index* through the last 10 s
of chunks, separately for each mic. The slope b is that AudioMoth's real sample
period (its clock is slightly off 384 kHz), and the jitter averages out. A
detection's `sample_pos` goes through this line to give its `header.stamp`.

**Gaps.** On `gap = true` (or an unexpected jump), that mic's detector and
clock fit restart. The first 0.5 s after that is needed for a new noise floor,
and the next ping is flagged `FLAG_AFTER_GAP`.

**Grouping into events.** Detections whose stamps are within 20 ms belong to
the same ping (pings are 1 s apart). An event is published when every mic has
reported, or 200 ms after it was opened, so one deaf mic doesn't block it.
A detection that arrives later still gets the right `ping_id`.

**Parameters** (`config/chirp_detector.yaml`): `service_name`, `mic_ids`
(default: all), `poll_period_ms` 20, `request_timeout_ms` 500, `max_samples`
38400, `detector_config` / `template` (default: those of `p7_ping_detector`),
`fft_size` 8192, `echo_window_ms` [0, 30], `publish_echo_raw` /
`publish_echo_envelope`, `group_tolerance_ms` 20, `event_timeout_ms` 200,
`clock_fit_window_s` 10, `stats_period_s` 10, `csv_path` (optional CSV of all
detections). Detection thresholds are **not** here: they are in
`p7_ping_detector/config/ping_detector.yaml`, shared with Python.

**Latency** (measured, replay): a ping is published about **61 ms** after it
arrives in the audio (worst case 82 ms). That's ≤20 ms poll + ≤16 ms
overlap-save block + 11 ms decision look-ahead + the 30 ms echo window. A
shorter echo window or poll period lowers it.

**Logs** every 10 s, per mic: speed (× real time), lag behind the recorder,
pings, gaps, plus process CPU and event counts.

## 6. Service (pull) or topic (push)?

The service is fine for this. The data rate is 7 mics × 384 kHz × 2 bytes = 5.4 MB/s. Measured with 7 mics and 20 ms polls:
the round trip is **1.0 ms median (2 ms worst)** at 115 kB per response. Pulling has a real
advantage: when the detector is slow, audio waits in the recorder's 5 s ring
buffer and the detector catches up; if it falls further behind, it gets an
explicit `gap`. A topic would silently drop old chunks instead. The downsides:
a service can't be recorded with `ros2 bag` (`ping/echo` holds the per-ping
audio, which is what ML needs), and polling adds up to 20 ms of latency
(irrelevant at 1 ping/s).

## 7. Validation

| Test | Result |
|---|---|
| `detect_wav` vs Python `ping_detect run` on all 16 WAVs (330 pings in 11 files), blocks of 4096, 7680 (= the node's 20 ms) and 1 536 000 samples | **identical**: same pings, same `sample_pos` (to the 3 decimals in the CSV), SNR, match, PSLR, clipping and flags (11/11 files PASS at every block size) |
| Full ROS chain: `replay_recorder` (quiet_1s.wav as 7 mics, real time) → `chirp_detector` → CSV | **7 × 60 of 60 pings, identical to Python**; 0 gaps, lag 0; every event has all 7 mics |
| Robustness: detector started before the recorder; detector frozen 7 s (> 5 s buffer); recorder frozen 1.5 s | waits for the service; both mics report the gap, restart, and the next ping is flagged `after_gap`; 2 request timeouts, then normal; clean shutdown |
| `colcon test p7_chirp_detector` | 17 gtests (overlap-save = direct sum for any chunking, filter, detector incl. block-size independence, clipping, intervals, echo window, quiet_1s.wav, clock fit, grouping) + cpplint/uncrustify/flake8/lint_cmake/xmllint: **100 checks, 0 failures** |
| `colcon test p7_ping_detector`, ring-buffer tests in `p7_recorder` | 26 and 9 tests pass |

The validation found **two bugs in the Python reference** (clipping check
reading the wrong audio, and PSLR measured on a cut-off window, both
only with small blocks). Both are fixed and tested
([ping_detector.md](ping_detector.md), section 9).

**Speed** (laptop, Intel Core Ultra 9 275HX): `detect_wav --mics 7` processes
7 × 60 s of audio in 4.0 s: **105× real time, 6.7% of one core** for 7 mics.
The whole node in the replay test (service, DSP, publishing): about **10% of
one core**. The Jetson's cores are slower, so expect roughly 3–5× more: still
well under one of its 6 cores. **Measure it there** (section 9).

To repeat the validation (inside the container):
```bash
python3 -m p7_ping_detector run recordings/ --out results/py       # needs PYTHONPATH=src/p7_ping_detector
ros2 run p7_chirp_detector detect_wav recordings/ --out results/cpp.csv
ros2 run p7_chirp_detector compare_detections.py results/py/detections.csv results/cpp.csv

ros2 launch p7_chirp_detector replay_detector.launch.py csv:=results/node.csv   # Ctrl+C after ~65 s
ros2 run p7_chirp_detector compare_detections.py results/py/detections.csv results/node.csv \
    --ref-file quiet_1s.wav
```

## 8. How to run

The image needs FFTW now (added to the Dockerfile), so **rebuild it once**
(laptop and Jetson): `docker compose build`, then `docker compose up -d`.
Inside the container (`docker exec -it p7-echolocation bash`):

```bash
colcon build --symlink-install && source install/setup.bash

# replay: quiet_1s.wav as 7 mics (from the repo root, paths are relative)
ros2 launch p7_chirp_detector replay_detector.launch.py
ros2 launch p7_chirp_detector replay_detector.launch.py wav:=recordings/pings3.wav mics:=3 rate:=2.0

# real microphones (mics, serials and ping period: src/p7_recorder/config/mics.yaml)
ros2 launch p7_chirp_detector live_detector.launch.py csv:=results/live.csv

# look at the output (second shell)
ros2 topic echo /ping/detection
ros2 topic echo /ping/event --no-arr
ros2 topic hz /ping/event

# offline: WAV -> CSV with the C++ detector, and its speed for 7 mics
ros2 run p7_chirp_detector detect_wav recordings/quiet_1s.wav --mics 7 --out /dev/null
```

## 9. Checklist for the Jetson with real microphones

1. `docker compose build` on the Jetson, then `colcon build`.
2. **CPU:** `ros2 run p7_chirp_detector detect_wav recordings/quiet_1s.wav --mics 7 --out /dev/null`.
   The last line says what share of one core 7 mics need.
3. **One mic, live:** `ros2 launch p7_chirp_detector live_detector.launch.py`.
   Expect "Pinging every 1 s", "recorder has 1 mic(s)", then every 10 s a
   line with ~10 pings, lag of a few ms, 0 gaps. No "input overflow" warnings.
4. **Timing:** `ros2 topic echo /ping/trigger` and `/ping/detection` side
   by side. The stamp difference between a trigger and its detection should be
   steady (ATmega + sound travel + audio latency). If it wanders by many ms,
   the timestamps need work.
5. **All 7 mics:** add them to `mics.yaml`; watch `top`. `multi_recorder`
   is Python with 7 audio streams: look for overflow warnings and its CPU.
   Check that `ping/event` has 7 detections.

## 10. Known limitations and next steps

- **Absolute time** is only as good as PortAudio's latency estimate (a few
  ms is likely). Relative times within a mic are sample-exact. Use step 4
  above to measure the offset, and calibrate against the LiDAR later if needed.
- **One template for all mics.** The speaker is directional, so the ping looks
  different at other angles (match 0.4–0.7 off-axis in the dataset). A
  template per mic is a parameter away (`template`), once there is data.
- **No echo detection yet.** `ping/echo` provides the envelope for it.
  The next step is subtracting the template's own ghost pattern, as described
  in ping_detector.md.
- **No flush at shutdown:** pings in the last ~50 ms before stopping are not published.
- **`recorder.py`** (old single-mic node) no longer works with
  `GetRecording` since the multi-mic change (it sets `response.recording`); use
  `multi_recorder`.
- **Two implementations** (Python reference and C++): change both together
  and run section 7 again.
