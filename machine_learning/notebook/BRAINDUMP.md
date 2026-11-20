HERE EVERYTHING LIES WHAT I THINK ABOUT!

Project memory for the echolocation ML work, collected from the Claude Code sessions (last update 2026-11-15).
Newest state first, history at the bottom.

## Where we stand (2026-11-15): first honest test, in a cluttered room

- Run `runs/20261115-201348` (committed: best.pt, log, metrics, top view): trained on A1_1-3 + obstacle_room +
  movement (35,970 pings, 12 epochs, best epoch 2 picked on A1_4). Test = cluttered_room, never trained on.

  | | A1-only run (v6) | A1 + my_bags | threshold baseline |
  |---|---|---|---|
  | A1_4 score (validation) | 35.2% | **42.2%** | 13.7% |
  | A1_4 range error | 31 cm | **14 cm** | |
  | A1_4 hit 3-4 m | 26% | **33%** | |
  | **cluttered_room score (test)** | 18.5% | **18.5%** | 7.2% |
  | cluttered range error | 62 cm | **45 cm** | 100 cm |
  | cluttered within 5 cm | 24% | **32%** | 5% |
  | cluttered found obstacles | **53%** | 42% | |
  | cluttered missed near (< 1 m) | **66%** | 76% | 100% |
  | cluttered hit 0-1 / 1-2 / 2-3 / 3-5 m | 29 / 30 / 7 / ~0% | 21 / 32 / 8 / ~0% | |

- The new data helps a lot in A1-like rooms. In the cluttered room both runs score the same (the 18.5% match is a
  coincidence, 5th digit differs): the new run is more precise when it reports, but reports less.
- Why the cluttered room is hard: 32% of its obstacle directions are within 1 m (A1_4: 10%), 77% within 2 m, and
  they are furniture, not flat walls. Near hits fall from 90% (A1) to 21-29%. The top view shows the net still
  tracing wall-like edges but missing scattered near clutter: it learned a wall prior. The obstacle room (2-3
  objects in a clean rectangle) is not enough clutter. The LiDAR's one plane often hits a thin leg while the sound
  reflects off tabletops and seats, so labels and echoes disagree more in clutter.
- Suspicion to test: per-mic direct templates average each mic's first ~6 ms, so when standing still, static
  echoes from objects closer than ~1 m end up in the template and are subtracted from every ping (note in
  echo_core direct_templates). Near walls in A1 were still hit 90%, so not the whole story, but clutter at
  0.3-1 m may suffer. Test: templates from the movement bags, re-score cluttered_room.
- Sync works while moving: movement bags 93-100% of pings on the line per mic. One test bag, clutteredRoom_3,
  has mic 1 at 0% (scored lowest, 12%, but too short to explain the gap).
- Next: (1) record 2-3 more cluttered rooms, train on some, keep cluttered_room as test; (2) put a cluttered room
  in validation, an empty A1 room picks the best epoch now (it chose epoch 2); (3) the template test above.

## Earlier state (2026-11-12): A1 only

- The network works: it finds walls by direction from sound alone. Rotating its predictions by 22.5/90/180 deg
  raises the range error from ~25 cm to 61/117/190 cm, so the direction information is real.
- Best run: `runs/20261112-184800` (v6 labels, best epoch 17 of 27), scored on A1_4, never trained on:

  | metric | v5 run 20261112-164621 | v6 run 20261112-184800 |
  |---|---|---|
  | score | 35.5% | 35.2% |
  | hit 0-1 / 1-2 / 2-3 / 3-4 / 4-5 m | 90 / 64 / 30 / 27 / 4% | 90 / 58 / 34 / 26 / 13% |
  | range error | 29 cm | 31 cm |
  | within 5 cm | 42% | 36% |
  | missed near obstacles (< 1 m) | 7.4% | 6.0% |
  | threshold baseline score | 13.5% | 13.7% |

- A1_4 also picked the best epoch, so these numbers are a bit optimistic. There is no separate test place yet:
  record one before trusting a final score.
- Score moves about +-1.5 points from epoch to epoch. One run each, single seed: small differences are noise.
- `false_alarm_pct` is NaN on A1: closed rooms have no "nothing" labels left after the v6 fix. Spurious reports
  still lower the score. A real false-alarm number needs a test place with open space beyond 5 m.
- Goal set earlier: okay certainty at >= 4 m (half of 3-5 m obstacles within 30 cm). Probably not reachable for
  walls hit at a slant with this hardware, see the 4-5 m findings.

## Findings

### The 4-5 m band (diagnosis on A1_4, v5 run)
- Of 4-5 m obstacle directions: 4% hit, ~10% had the right range but were filtered out (P(nothing) > 0.5 or sigma
  too big), ~78% had the wrong range. Loosening the reject filter can add at most ~10 points.
- 97% of the wrong ranges were too near, median -2.3 m (reports at ~1.4-3.3 m). Not one fixed range per
  session, so not a clean ceiling or floor echo.
- Ghosts (multipath) cannot cause too-near errors: by the triangle inequality a bounced echo always appears at or
  behind the real wall in its arrival direction. Too-near means energy in the wrong direction: leakage.
- Physics: at 40-80 kHz (7 mm waves) a painted wall is a mirror. The robot hears each wall's perpendicular foot
  point, corners (retroreflectors) and edges; slanted wall parts send the sound away and are nearly silent. With
  only the 3-4 mics facing a direction, the foot-point echo leaks sideways at its own range. That is the arcs
  tangent to the walls in the top view. A slanted wall at 4.5 m may never echo back.
- Ghosts do show up as too-far errors at 1-3 m (about half of the wrong ranges there).
- Rooms were empty, so furniture is ruled out. 2D LiDAR only, by scope.

### LiDAR blind wedges (fixed in v6)
- The speaker is held over the LiDAR by 3 thin (2 mm) poles. ~10% of the 3,239 beams per turn return nothing,
  always in the same robot-relative directions (around +-75, +-135 deg and behind, identical in all bags).
- Before v6, the two fully hidden direction slots (-129.4 and +157.5 deg) were labelled "nothing within 5 m"
  although a wall was there. On A1_4 every "nothing" label (2.4%) was such an error, so the v5 false-alarm rate
  (30.7%) was mostly fake. Rotation augmentation spread the wrong labels to every heading.
- v6: step 1 keeps the angle of no-return beams; a direction is masked when > BLIND_FRACTION (0.8) of its beams
  return nothing. 0.5 also masked partly hidden slots whose other beams still saw the wall, 0.8 masks exactly
  the two bad slots. Result: 4-5 m hits 4% -> 13%, overall score unchanged.
- The poles are much thinner than the wavelength, so they should barely affect the sound.

### Other lessons
- Validation loss is a poor guide: it rises while the scan gets better (it punishes confident wrong far ranges).
  Pick runs by score_pct, hit % per band, missed obstacles and the top-view plot.
- Doppler cannot tell a bounced echo when standing still (static reflections do not change frequency). Moving, the
  frequency shift is ~290 Hz at 1 m/s and 50 kHz, but the chirp turns it into ~10 us (~2 mm) of delay, so a single
  ping cannot measure it. The usable motion cue is range change across pings: a real reflector moves at
  v*cos(theta) per ping (5 cm per ping at 1 m/s and 60 deg), leakage and ghosts move at the wrong rate.

## Plans and next steps

1. Record a short walk: check sync while moving (mics 1 and 2 barely heard the direct chirp with the old forward
   speaker) and Spot's own ultrasonic noise.
2. Record moving data with the LiDAR on, including one new place never trained on (= first real test set).
3. Motion-compensated stacking: shift the older stacked pings into the current robot frame with odometry
   (turning = roll the rows, moving = shift each direction's range by v*cos(theta)*dt). Real walls then line up
   across the stack, leakage and ghosts do not. A longer history (8-10 pings) helps far ranges.
4. Motion labels: one LiDAR turn takes 0.1 s and a chirp can be 0.06 s from its scan (6 cm at 1 m/s, label sigma is
   2 cm). Deskew with odometry, or later build a short local LiDAR map and read each label from it (also fills
   the blind wedges).
5. Mapping layer: the network reports what it hears plus sigma; a Kalman filter / map accumulates over motion with
   odometry only and fills in the slanted far walls as the foot points slide along them.
6. Ideas not started: per-mic range profiles or CLEAN deconvolution to reduce leakage (helps 2-4 m, cannot create
   echoes from silent wall parts); score only acoustically visible LiDAR points; teach the net to infer wall
   lines (well posed in empty rooms, may invent walls in clutter).

## Deployment on the robot

- Target: Jetson Orin Nano, 10 Hz, robot moving. The LiDAR is for data collection only, not run at deployment.
- Keep the LiDAR and its poles physically mounted (just off): they reflect sound next to the array and are part
  of what the network learned. Removing them means re-recording training data.
- Timing on the RTX 2080 PC: ping_to_image 32 ms per ping (1 CPU core), session_templates over 100 pings 1.36 s,
  network 1.94 M weights / 1.72 G multiply-adds, 31 ms on 1 CPU thread, 12 ms on 4, 6 ms on the GPU.
- Estimate on the Orin: network ~5-15 ms on the GPU with TensorRT FP16; the numpy front-end on one ARM core
  ~70-100 ms (too tight) and the whole-session sync seconds (does not fit).
- Plan: front-end on the GPU (FFT matched filter + delay-and-sum), incremental sync (find the direct chirp in the
  new ping only, update the drift line, rebuild templates every ~10 s in the background), whole chain in one
  PyTorch GPU process first, TensorRT only if over budget. Publish a LaserScan stamped at the chirp time
  (nothing = inf) with sigma for the Kalman filter. Latency ~50 ms listening + 15-30 ms processing.
- Step 5 already exports ONNX + a settings JSON for the node. No robot node exists in src/ yet.

## Hardware (verified)

- Robot: Spot. Computer: Jetson Orin Nano, ROS 2 Jazzy in Docker (repo Dockerfile), odometry on /odom.
- Trigger: Jetson header pin 33 = GPIO_PE6 = board label D13, drives the Polaroid driver board SIGNAL (active high).
- LiDAR: RPLidar S3, 2D 360 deg, 3,239 beams per turn, ~40 m range.
- Storage: 256 GB SSD, plain Ubuntu. Keep data small (FLAC measured at 0.35x WAV).
- Chirp: not a plain 50 kHz burst. Two down-sweeps, ~80 -> 33 kHz over 0-1.6 ms then ~64 -> 40 kHz over
  1.6-4.8 ms, ~5 ms in total, most energy 40-55 kHz. Echoes die out after ~50 ms in normal rooms. Template from
  recordings/data/quiet_1s_reference.wav. 10 Hz now (1 Hz in the early anechoic bags).
- Mics: 7 AudioMoths over USB at 384 kHz, ring of ~21 cm (radius 10.65 cm, hole 16.5 mm anticlockwise, confirmed),
  cone speaker in the centre. Geometry in the src/p7_description URDF, copied to echo_core MIC_POSITIONS_M.
- Recorder: p7_cpp_recorder only (the Python one is removed). /recordings = MicRecordings (7 x mic_id, serial,
  first_sample, int16[4096]) at ~94 Hz, plus /temperature and /humidity, no trigger topic.
- AudioMoth USB packets get lost (~1 in 8 pings, 384 samples = 1 ms jump, invisible in first_sample, ALSA never
  reports it), so every ping is synced on the direct chirp in software. Direct chirp 25-50 dB above the median.
- Speaker: cone, medium gain (high gain clips and adds no SNR, the noise is the AudioMoths' own).
- MIC_DELAY_CORRECTION_S stays zero (decision 2026-11-03, no wall calibration).

## Data and setup

- A1 dataset: 49 standing bags `standing_still_<series>_<n>`, ~60 s each, ~600 pings each, all 100% sync.
  Location A1_<series>: train A1_1-3 (24,753 pings, 41 positions), val A1_4 (4,801 pings, 8 positions).
  Rotation augmentation turns each position into up to 64 headings.
- my_bags dataset (recorded 2026-11-13, in data/my_bags): 30 bags, ~10 Hz chirps, /scan and /tf_static, NO /odom
  (only the camera IMU), new /chirp_emitted trigger topic (useful for the live node).
  - obstacle_room = with2obstecle 1-9 + with3obstecle 1-4 + standing_still_10_1: 14 bags, ~8,200 pings, train.
  - movement = movement 1-6: robot walking, ~3,000 pings, train. Its LiDAR shows the obstacle room (or one like it).
  - cluttered_room = clutteredRoom 1-10: ~5,400 pings, TEST, never trained on.
- Split rule: by room, never by recording, or the test score looks better than it is.
- Step 1 must be run per series with `--location A1_<series>` (my_bags: `--location obstacle_room` etc.), or the
  locations are lost.
- Step 2 runs one process per physical core (8): 79 sessions in 13 min instead of ~42, output identical. It is
  memory-bandwidth bound (the beamforming gathers); the GPU front-end planned for the Orin is the real speed-up.
- CUDA PC (RTX 2080, from 2026-11-12): Python 3.11.9 (3.11.18 has no Windows installer), PyTorch 2.6 + cu124,
  venv in machine_learning/.venv, data in d:\GitHub\p7-echolocation\data (git-ignored).

  ```powershell
  $env:ECHO_DATA_DIR = "d:\GitHub\p7-echolocation\data"
  cd d:\GitHub\p7-echolocation\machine_learning
  .\.venv\Scripts\python.exe 1_convert_bags.py <bags of series s> --location A1_<s>   # ~4 min per series
  .\.venv\Scripts\python.exe 2_make_dataset.py                                       # ~13 min, 8 processes
  .\.venv\Scripts\python.exe 3_train.py                                              # ~3.3 min per epoch (36k pings)
  .\.venv\Scripts\python.exe 4_evaluate.py runs\<run>                                # TEST_LOCATIONS, metrics + top view
  ```

## Code conventions

- Comments in machine_learning/ and echo_core/: `#comment` with no space, short; no docstrings.
- Keep code simple: smallest working version, fewest files, no extra abstractions. We are robotics students and
  must understand the code later.
- No Claude attribution (Co-Authored-By, "Generated with") in commits or PRs.

## History

- 2026-11-03: anechoic test bags show the 384-sample USB jumps; per-ping direct-chirp sync required.
- 2026-11-09: forward vs cone speaker, medium vs high gain tested; cone + medium chosen, new cone data from 11-10.
- 2026-11-10: sync fixed (per-mic templates, session-wide drift line, USB jump tracking), v2. 96-100% of pings on
  the line. Still no direction information in the images; 3-epoch training missed 99% of obstacles.
- 2026-11-12: object test: object seen at its range, configured mic order fits best, but the image covered only
  -32..+31 deg. Image made 360 deg (64 rows x 5.625 deg, 6 beams per row), v3: object smeared over all directions.
  Per-mic delay fits from objects and 104 LiDAR walls failed. Fix found: FACING_DEG = 90 (a beam uses only the
  mics facing it, the cone housing shadows the rest), v4.
- 2026-11-12: first working network on A1 (run 20261112-123953): range error 23 cm, missed near 20%, reported only
  27% of obstacle directions. Committed a3cfb24.
- 2026-11-12: v5 (committed e2d3726): rotation augmentation, wrap-round convolutions, distance-aware label sigma,
  "nothing" = P > 0.5, best epoch by score_pct, BLOCKED_M 0.35. First CUDA run 20261112-164621: score 35.5%.
- 2026-11-12: v6: LiDAR-blind directions masked. Run 20261112-184800: 4-5 m hits 4% -> 13%.
- 2026-11-15: my_bags added (obstacle room, movement, cluttered room). Step 2 parallelised. Run 20261115-201348:
  A1_4 42.2%, first honest test on cluttered_room 18.5% (same as the A1-only run).
- Old data on the previous PC: inno bags in C:\Users\thor2\echo_data (17,401 pings, forward speaker), test bags in
  C:\Users\thor2\echo_test and echo_test10.
