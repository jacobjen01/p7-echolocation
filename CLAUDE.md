# p7-echolocation

Modular ultrasonic sensor tower for a mobile robot. A speaker on top emits a
chirp ("ping"); microphones on the tower receive the direct ping plus echoes.
Signal processing + ML turn the echoes into obstacle information for mapping,
and later for safe navigation. A 2D LiDAR is the ground truth for labelling
training data. Target: **7 microphones**; designs must work for 1 to 7.

## Hardware

- Mics: AudioMoth (USB microphone mode), 384 kHz, 16 bit, mono per device.
  Each has its own clock and variable USB latency, so mics are NOT
  sample-synchronised with each other or with the trigger.
- Speaker: SensComp Series 7000 electrostatic, loudest 55–62 kHz,
  **directional** (17° at −3 dB, side lobes). Driver: ATmega328 (internal RC
  clock), MOSFET, SensComp 6500 transformer, square-wave drive, triggered by
  Jetson GPIO 33 (~1 ms Linux jitter).
- Compute: Jetson Orin Nano. ROS 2 Jazzy in Docker (`ros:jazzy-ros-base`,
  workspace `/home/p7-echolocation`, `ROS_DOMAIN_ID=69`, Fast DDS).

## Packages

- `src/p7_interfaces` — `GetAudio` (streaming read by cursor), `GetRecording`
  (fire one ping + 75 ms snapshot), `MicRecording`, `PingDetection`,
  `PingEcho`, `PingEvent`, `PingTrigger`.
- `src/p7_recorder` (Python) — `multi_recorder` (AudioMoths → 5 s ring buffer
  per mic, services `get_audio` + `get_recording`, ping timer → `ping/trigger`,
  config `config/mics.yaml`), `replay_recorder` (WAV files → same `get_audio`),
  `audio_buffer.py` / `audio_service.py` (shared, no hardware), `audio_plotter`.
  `recorder.py` is the old single-mic node and is broken by the GetRecording change.
- `src/p7_chirp_detector` (C++) — real-time node `chirp_detector` (polls
  `get_audio`, one detector per mic, publishes `ping/detection|echo|event`),
  library `chirp_dsp` (no ROS), offline `detect_wav`, `scripts/compare_detections.py`,
  launch `replay_detector.launch.py` / `live_detector.launch.py`.
  Design, validation, Jetson checklist: **`docs/chirp_detector.md`**.
- `src/p7_ping_detector` (Python) — offline reference detector + template
  builder + plots (`ping_detect run|build-template|export-template|plot`).
  Its `config/ping_detector.yaml` and `templates/ping_template_v1.{npz,yaml}`
  are used by the C++ node too. Design + dataset findings: **`docs/ping_detector.md`**.
- `recordings/` — WAV dataset (in git). `quiet_*` = acoustic lab, usable;
  `quiet_off*` = transmitter off; `pings*.wav` = older setup, different ping.
- `results/` — tool output, git-ignored.

## Rules

- **The C++ detector is a line-by-line port of the Python one.** Change both
  together, then check they still agree (must be 11/11 PASS):
  `detect_wav recordings/ --out cpp.csv` vs `ping_detect run recordings/`, via
  `compare_detections.py`. After rebuilding a template, also run
  `ping_detect export-template` (a test checks the .yaml matches the .npz).
- Detection results must not depend on the block size (tests check this in both).
- No logging/ROS calls inside PortAudio callbacks. Fill int16[] message fields
  with `array.array('h', a.tobytes())`, never a numpy array (300x slower).
- **Never `colcon build` on the host**: `build/ install/ log/` are shared with
  the container through the volume mount, and host builds bake in host paths.
  Build only inside the container (`docker exec -it p7-echolocation bash`).
  To test without touching the repo, use a throwaway container that copies `src/`.
- Style: Python = ament flake8 (99 chars, single quotes, google import order)
  + pep257 (multi-line docstrings start on the second line). C++ = ament
  uncrustify + cpplint (no copyright rule); `ament_uncrustify --reformat`.

## Commands

```bash
# offline Python tool on the host (no build needed)
export PYTHONPATH=src/p7_ping_detector
python3 -m p7_ping_detector run recordings/ --out results/ [--plot]

# inside the container
colcon build --symlink-install && source install/setup.bash
colcon test --packages-select p7_chirp_detector p7_ping_detector && colcon test-result --verbose
ros2 launch p7_chirp_detector replay_detector.launch.py          # 7 simulated mics
ros2 launch p7_chirp_detector live_detector.launch.py            # real AudioMoths
ros2 run p7_chirp_detector detect_wav recordings/quiet_1s.wav --mics 7 --out /dev/null   # CPU
```

## Working with the user

- Explore first, propose a plan, and wait for approval before larger work.
- Explain signal-processing and ROS choices in simple terms; the user is learning.
- Work on branch `windowing`; don't create branches; commit only when asked.
