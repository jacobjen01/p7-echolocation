# p7_chirp_detector

Real-time ping (chirp) detector for the echolocation tower, written in C++ for ROS 2 Jazzy.

It gets the raw audio of all microphones from `multi_recorder` and finds the
**direct ping** (the sound that goes straight from the speaker to the mic) in
each microphone's audio. It then publishes when each ping arrived, how clean
the detection was, and the audio right after it, which contains the echoes.

> Full design, validation results and the Jetson checklist:
> [docs/chirp_detector.md](../../docs/chirp_detector.md).
> The Python version of the same detector (reference, plots, template):
> [docs/ping_detector.md](../../docs/ping_detector.md).
> What changed in the other packages (Dockerfile, recorder, interfaces) and why:
> [docs/changes_chirp_detector.md](../../docs/changes_chirp_detector.md).

---

## 1. The big picture

```
  AudioMoth mic0 … mic6
          │ USB, 384 kHz, 16 bit
          ▼
 ┌──────────────────────┐   request every 20 ms    ┌───────────────────────┐
 │    multi_recorder    │ ◄─────────────────────── │    chirp_detector     │
 │  (p7_recorder, Py)   │   /get_audio (service)    │  (this package, C++)  │
 │  last 5 s per mic    │ ───────────────────────► │  one detector per mic │
 │  pulses the speaker  │   new audio of each mic   │                       │
 └──────────────────────┘                           └───────────┬───────────┘
          │ /ping/trigger (topic, for checking)                │ topics
          ▼                                                     ▼
                                          /ping/detection   one message per mic per ping
                                          /ping/echo        audio right after the ping
                                          /ping/event       all mics' detections of one ping
                                                            │
                                                            ▼
                                             next node (fusion with the LiDAR)
```

Two kinds of ROS 2 communication are used:

| | Service (input) | Topic (output) |
|---|---|---|
| Works like | a question and an answer | a radio broadcast |
| Who starts it | `chirp_detector` asks | `chirp_detector` sends |
| Who gets it | only the node that asked | every node that subscribes |
| Used for | getting audio from `multi_recorder` | giving results to the next node |

**Testing without hardware:** `replay_recorder` (in `p7_recorder`) offers the
same `/get_audio` service, but plays WAV files instead of AudioMoths.
`chirp_detector` can't tell the difference.

---

## 2. Input: getting the audio (`/get_audio`)

Service type: `p7_interfaces/srv/GetAudio`, served by `multi_recorder` or `replay_recorder`.

**Request** (sent by `chirp_detector` every 20 ms):

| Field | Meaning |
|---|---|
| `string[] mic_ids` | which mics, e.g. `["mic0", "mic1"]`; empty = all |
| `uint64[] from_sample_index` | per mic: "start at this sample number" (the **cursor**); 0 = start from the newest audio |
| `uint32 max_samples` | at most this many samples per mic (38 400 = 0.1 s) |

**Response:** `success`, `message`, and one `MicRecording` per mic:

| Field | Meaning |
|---|---|
| `mic_id`, `serial`, `sample_rate` | which mic, and 384 000 Hz |
| `int16[] data` | the new raw samples (usually 20 ms = 7 680 samples) |
| `first_sample_index` | the sample number of `data[0]` in this mic's stream |
| `stamp` | when `data[0]` was recorded (ROS time) |
| `gap` | `true` = some audio is missing just before `data[0]` |
| `newest_sample_index` | how much audio the recorder has (shows how far behind we are) |

**The cursor.** For each mic the node remembers where it stopped:
next `from_sample_index` = `first_sample_index` + number of samples received.
So no sample is ever lost or used twice. Asking again with the same cursor
returns the same audio, so after a timeout it is safe to simply ask again.

**What can go wrong, and what the node does:**

| Situation | What happens |
|---|---|
| `multi_recorder` isn't running yet | the log says "waiting for service", and it starts as soon as the service appears |
| no answer within 500 ms | the request is dropped and sent again |
| the detector is slower than real time | audio waits in the recorder's 5 s buffer; the next request gets more, and the node asks again at once to catch up |
| more than 5 s behind, or the USB driver lost samples | `gap = true`: that mic's detector restarts, and the next ping gets the flag `AFTER_GAP` |

---

## 3. How a ping is found (one pipeline per microphone)

Every AudioMoth has its own clock, so every mic gets its own independent
detector. The steps are the same as in the Python tool, with the same
numbers and the same results:

**1. Bandpass filter, 20–70 kHz, plus narrow notches at 44.5 and 61.45 kHz.**
Keeps only the ping's frequencies and removes steady tones, DC and audible
noise. The filter only works forwards in time, the way a live system must.
Its small delay (9.3 samples) is corrected later.

**2. Matched filter.** The node slides a recorded example of a clean ping
(the **template**, 5.5 ms long) along the audio and measures how similar they
are at every position. Where a ping is, the result has a sharp peak. This is
done with the FFT using *overlap-save*: the audio is cut into overlapping
pieces of 8 192 samples, each piece is processed with one FFT, and the
pieces join seamlessly. The magnitude of the result is the **envelope**, a
smooth curve that is high where the audio looks like the ping.

**3. Noise floor.** The node computes the median of the envelope over each
0.5 s window. Pings are short, so the median is "the normal background level".

**4. Threshold.** A ping candidate starts where the envelope rises **20 dB**
above the noise floor.

**5. Pick the peak.** The node takes the highest point in the next **6 ms**.
The template has small side peaks ("ghost peaks") up to 5.5 ms before and
after the real peak, so this window must be that long. A **parabola** through
the peak and its two neighbours gives the position to a fraction of a sample.

**6. Match check.** Match = envelope / energy of the audio under the template:
1.0 means it looks exactly like the ping, 0 means nothing like it. Below 0.2
the candidate is skipped: it is a loud noise, not a ping, and the search goes on.

**7. Hold-off.** After a ping, the node ignores the next 0.7 s. That part
contains the ping's own echoes, and the next ping comes after about 1 s.

**8. Quality checks.** SNR, match, PSLR (how much stronger the peak is than
anything in the 5 ms after it), clipping, and the interval since the previous
ping. Anything unusual sets a flag (section 4).

**9. Time.** Each chunk of audio comes with (sample number, time). The node
fits a straight line through these pairs (last 10 s, per mic). That averages
out the USB timing jitter and follows the AudioMoth's clock drift. The ping's
sample position then goes through the line to give its ROS time.

**10. Echo window.** The node waits until 30 ms after the ping have arrived,
then publishes. A ping is published about **60 ms** after it reached the mic.

**11. Group the mics.** Detections from different mics less than 20 ms apart
are the same ping. They get the same `ping_id` and form one event. The event
is sent when all mics have reported, or after 200 ms if a mic is missing.

> The thresholds come from `p7_ping_detector/config/ping_detector.yaml` and
> the template from `p7_ping_detector/templates/ping_template_v1.yaml`, the
> **same files** the Python tool uses. Change detection settings there, not here.

**Threads.** The ROS thread only sends the requests and puts the answers in a
queue, so it never waits and never does heavy work. One worker thread does
all the signal processing (steps 1–11) and the publishing.

---

## 4. Output: what is published

All three are **topics** with reliable QoS and depth 100. Message types are in `p7_interfaces/msg`.

### `/ping/detection`: `PingDetection`, one per mic per ping

| Field | Meaning |
|---|---|
| `header.stamp` | ROS time when the ping arrived at this mic (its start) |
| `header.frame_id` | the mic name |
| `ping_id` | the same number on every mic for the same ping |
| `mic_id` | e.g. `"mic0"` |
| `sample_pos` | exact position of the ping start in this mic's stream (fractions of a sample) |
| `snr_db` | how far the peak is above the noise floor (dB) |
| `match` | similarity to the template, 0..1 |
| `pslr_db` | peak-to-sidelobe ratio (dB) |
| `clipped` | `true` if the mic was overloaded |
| `interval_ms` | time since this mic's previous ping (≈ 1000) |
| `missed_before` | how many pings were probably missed before this one |
| `quality_flags` | 0 = ok; otherwise a sum of the flags below |

| Flag | Value | Meaning |
|---|---|---|
| `FLAG_LOW_SNR` | 1 | less than 25 dB above the noise |
| `FLAG_LOW_MATCH` | 2 | doesn't look much like the template (match < 0.5) |
| `FLAG_CLIPPED` | 4 | the mic was overloaded |
| `FLAG_LOW_PSLR` | 8 | something almost as strong right after the peak |
| `FLAG_NEAR_EDGE` | 16 | ping cut off at the start/end of the audio |
| `FLAG_MISSED_BEFORE` | 32 | the previous ping(s) were not found |
| `FLAG_INTERVAL_SHORT` | 64 | less than 995 ms since the previous ping |
| `FLAG_INTERVAL_LONG` | 128 | more than 1005 ms since the previous ping |
| `FLAG_AFTER_GAP` | 256 | first ping after missing audio |

Example: `quality_flags = 6` = 2 + 4 = low match **and** clipped.

### `/ping/echo`: `PingEcho`, one per mic per ping

The audio right after the ping, where the echoes are. It's the input for echo
detection and for the ML training data.

| Field | Meaning |
|---|---|
| `header`, `ping_id`, `mic_id` | same as the matching `PingDetection` |
| `sample_rate` | 384 000 |
| `window_start_ms` | 0 = the window starts at the direct ping |
| `noise_floor` | `envelope / noise_floor` = SNR at that point |
| `int16[] raw` | 30 ms of raw samples from the ping start (11 520 values) |
| `float32[] envelope` | 30 ms of matched-filter envelope from the ping peak (11 520 values) |

**How to read the index:** `i` = `i / 384 000` seconds after the direct
ping. An echo from an object `d` metres away arrives about `2·d / 343` s later:

| Object distance | Echo delay | Index `i` |
|---|---|---|
| 0.5 m | 2.9 ms | ≈ 1 120 |
| 1.7 m | 9.9 ms | ≈ 3 810 |
| 5 m | 29 ms | ≈ 11 200 |

### `/ping/event`: `PingEvent`, one per physical ping

| Field | Meaning |
|---|---|
| `header.stamp` | the earliest arrival time among the mics |
| `ping_id` | the ping's number |
| `PingDetection[] detections` | one per mic that heard it, in mic order (a missing mic = not detected) |

### How the next node uses this

1. Subscribe to `/ping/event`, to know when a ping happened and which mics heard it.
2. Subscribe to `/ping/echo`, matched to the event by `ping_id` and `mic_id`, for the echo data.
3. Match `header.stamp` with the LiDAR scan of the same moment.

### Also in the log (every 10 s)

Per mic: speed (× real time), lag behind the recorder, pings, gaps. Also the
process CPU use, and how many events were complete or incomplete.

---

## 5. Useful commands

All commands run **inside the Docker container**, from the repo root
(`docker exec -it p7-echolocation bash`). Never build on the host.

### Build and test

```bash
colcon build --symlink-install && source install/setup.bash
colcon test --packages-select p7_chirp_detector && colcon test-result --verbose
```

### Run

```bash
# Without hardware: quiet_1s.wav played as 7 mics, in real time
ros2 launch p7_chirp_detector replay_detector.launch.py

# Other file, 3 mics, twice as fast, write all detections to a CSV
ros2 launch p7_chirp_detector replay_detector.launch.py \
    wav:=recordings/pings3.wav mics:=3 rate:=2.0 csv:=results/replay.csv

# Real AudioMoths (mics, serials, ping period: src/p7_recorder/config/mics.yaml)
ros2 launch p7_chirp_detector live_detector.launch.py
ros2 launch p7_chirp_detector live_detector.launch.py csv:=results/live.csv

# Only the detector (when a recorder is already running)
ros2 run p7_chirp_detector chirp_detector
ros2 run p7_chirp_detector chirp_detector --ros-args -p echo_window_ms:="[0.0, 20.0]"
```

`replay_detector.launch.py` arguments: `wav` (default `recordings/quiet_1s.wav`),
`mics` (7), `rate` (1.0 = real time), `loop` (false), `csv` (empty = no file).

### Look at the output

```bash
ros2 topic list                                   # /get_audio, /ping/detection, /ping/echo, ...
ros2 topic echo /ping/detection                   # every detection
ros2 topic echo /ping/event --no-arr              # events (--no-arr hides long arrays)
ros2 topic echo /ping/echo --no-arr               # echo windows without the 11 520 numbers
ros2 topic echo /ping/detection --field quality_flags
ros2 topic hz /ping/event                         # should be about 1 Hz
ros2 topic echo /ping/trigger                     # when multi_recorder pulsed the speaker
ros2 interface show p7_interfaces/msg/PingDetection
ros2 interface show p7_interfaces/srv/GetAudio
ros2 node info /chirp_detector                    # its service client and publishers
ros2 param list /chirp_detector
```

### Record for later (e.g. ML training data)

```bash
ros2 bag record /ping/event /ping/echo /ping/trigger /scan    # /scan = the LiDAR topic
```

### Offline: WAV files → CSV, without ROS

```bash
# Same CSV columns as the Python tool ("ping_detect run")
ros2 run p7_chirp_detector detect_wav recordings/quiet_1s.wav --out results/cpp.csv
ros2 run p7_chirp_detector detect_wav recordings/ --out results/cpp.csv      # whole folder

# Speed: how much CPU would 7 mics need?
ros2 run p7_chirp_detector detect_wav recordings/quiet_1s.wav --mics 7 --out /dev/null
```

Options: `--config`, `--template`, `--block N` (samples per block, default
7680 = 20 ms), `--fft N` (default 8192), `--mics K`, `--out FILE` (`-` = screen).

### Check that C++ and Python still agree

```bash
export PYTHONPATH=src/p7_ping_detector
python3 -m p7_ping_detector run recordings/ --out results/py
ros2 run p7_chirp_detector detect_wav recordings/ --out results/cpp.csv
ros2 run p7_chirp_detector compare_detections.py results/py/detections.csv results/cpp.csv
# expected: "11 of 11 compared streams PASS"

# the same for the live node's CSV (replay of quiet_1s.wav)
ros2 run p7_chirp_detector compare_detections.py results/py/detections.csv results/replay.csv \
    --ref-file quiet_1s.wav
```

---

## 6. Parameters (`config/chirp_detector.yaml`)

| Parameter | Default | Meaning |
|---|---|---|
| `service_name` | `get_audio` | where to get the audio |
| `mic_ids` | all | which mics to use |
| `poll_period_ms` | 20 | how often to ask for new audio |
| `request_timeout_ms` | 500 | no answer → ask again |
| `max_samples` | 38400 | max samples per mic per request (0.1 s) |
| `detector_config` | `""` | `""` = `ping_detector.yaml` of `p7_ping_detector` |
| `template` | `""` | `""` = the template named in that config (`.yaml` version) |
| `fft_size` | 8192 | matched-filter FFT size (≥ 2 × template length) |
| `echo_window_ms` | `[0.0, 30.0]` | which part after the ping goes into `/ping/echo` |
| `publish_echo_raw` / `publish_echo_envelope` | true / true | what `/ping/echo` contains |
| `group_tolerance_ms` | 20 | detections closer than this = the same ping |
| `event_timeout_ms` | 200 | send an event even if some mics are missing |
| `clock_fit_window_s` | 10 | how much history the time line uses |
| `stats_period_s` | 10 | log interval (0 = off) |
| `csv_path` | `""` | also write all detections to this CSV |

Detection thresholds (20 dB, 6 ms, 0.7 s, …) are **not** here. They are in
`src/p7_ping_detector/config/ping_detector.yaml`, shared with the Python tool.

---

## 7. Files

```
config/chirp_detector.yaml       node parameters
launch/replay_detector.launch.py replay_recorder + chirp_detector (no hardware)
launch/live_detector.launch.py   multi_recorder + chirp_detector (real mics)
src/chirp_detector_node.cpp      the ROS node: requests, queue, worker thread, publishing
src/ping_detector.cpp            detection for one mic (port of the Python detect.py)
src/matched_filter.cpp           overlap-save matched filter with FFTW
src/sos_filter.cpp               bandpass + notch filter
src/clock_fit.cpp                sample number -> ROS time (straight-line fit)
include/.../event_grouper.hpp    groups the mics' detections into events
src/detector_config.cpp          reads ping_detector.yaml and the template
src/detect_wav.cpp               offline tool: WAV -> CSV
src/wav_reader.cpp, detection_csv.cpp   helpers for detect_wav
scripts/compare_detections.py    C++ vs Python check
test/                            unit tests (gtest)
```

---

## 8. Common problems

| Symptom | Likely cause |
|---|---|
| `waiting for service /get_audio ...` keeps repeating | no recorder running: start `multi_recorder` or `replay_recorder` |
| `cannot read .../ping_template_v1.yaml` | run `python3 -m p7_ping_detector export-template` (with `PYTHONPATH=src/p7_ping_detector`), then rebuild |
| `template was built with different filter settings` | `ping_detector.yaml` filter section changed: rebuild the template |
| no detections at all | check `ros2 topic echo /ping/trigger` (is the speaker pulsed?), and the speaker/mic geometry; `ping_period_s` in `mics.yaml` must be > 0 |
| many `low_match` flags | the ping looks different from the template (other setup or angle): build a new template for it |
| `audio missing ... restarting its detector` | the detector fell > 5 s behind, or the USB driver lost samples: check CPU load and the recorder's overflow warnings |
| CMake can't find `fftw3` | the Docker image is old: `docker compose build` (the Dockerfile installs `libfftw3-dev`) |
