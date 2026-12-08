HERE EVERYTHING LIES WHAT I THINK ABOUT!

Project memory for the echolocation ML work, collected from the Claude Code sessions (last update 2026-12-02).
Newest state first, history at the bottom.

## 2026-12-02: incidence angle, odometry check, motion-compensated stacking (no new recordings)

**AI-LAB service window 2026-12-03** (https://hpc.aau.dk/ai-lab/service-windows/ lists AI-LAB 03/12, offline
00:01-23:59). The Slurm reservation `root_22` is set from 12-03 00:01 to 12-31 23:59 on all nodes, most likely a
placeholder the admins delete when done. Slurm only starts jobs that end before it, so only two short runs fitted
on 12-02; jobs submitted now wait in the queue until it is lifted.

### Odometry in the sessions (AI-LAB `~/echo_data/sessions`)
- Every walk_*, clean_* and hallway session has a pose for 100% of pings (only `standing_clean4obj_1` has none).
  obstacle_room, movement and cluttered_room exist on AI-LAB only as processed files (no session file, and no /odom anyway).
- Walking speed 0.3-0.45 m/s. In the 4-ping stack the oldest ping is 14 cm (median) to 16.5 cm (p99) away from
  the newest, more than the 10 cm hit tolerance near the robot; the heading changes by more than one row (5.6 deg) in
  16% of stacks. With 8 pings: 32-37 cm and 25%. So the stacked pings were smeared while walking.

### Incidence angle (the "two LiDAR points" idea)
One-off analysis (`~/claude_tmp/incidence.py` on AI-LAB, not in git): for every labelled direction, a line fitted
through the LiDAR points within 10 cm of the target gives the wall's incidence angle (0 = hit square-on).
Linearity > 0.15 (not a line) = corner or clutter. Model walkval32; train = every 20th ping of training
sessions, val = walk_14, test = hallway + walk_11 (every 2nd ping).

walkval32 hit % by incidence (all ranges / 0-1 m / 1-2 m):

| incidence | train | val (walk_14) | test (hallway + walk_11) |
|---|---|---|---|
| 0-10 deg | 83-85 / 87-88 / 90 | 58-62 / 86-92 / 73-74 | 42-51 / 77-86 / 46-56 |
| 10-30 deg | 84 / 86-90 / 91 | 53-58 / 75-85 / 61-69 | 45-50 / 68-79 / 44-55 |
| 30-45 deg | 80 / 78 / 88 | 40 / 50 / 50 | 32 / 48 / 36 |
| 45-90 deg | 71-76 / 58 / 79-84 | 5-17 / 14-17 / 9-26 | 6-14 / 12-35 / 9-20 |
| corner / clutter | 69 / 71 / 79 | 24 / 43 / 32 | 16 / 39 / 19 |

- **Big generalisation gap:** the same model scores 74% on training sessions, 32% on walk_14 and 23% on the test
  places. On training data it still "hits" 60-80% of walls seen at 45-90 deg, on new places 5-17%: those labels
  are memorised room layouts, not heard. Slanted walls (> 30 deg) are 25-30% of all obstacle directions.
- On new places 3-5 m is ~5-12% even square-on: far failure is not only slanted walls.
- Corners/clutter are 35% of test directions (hallway, library walk) and are hit only 16%.
- Scoring only "audible" directions (line < 30 deg, or corner) lifts test 22.7 -> 26.2 and val 32.2 -> 41.0.
  Worth reporting next to the full score: it shows how much of the gap is physics.
- My echo-strength measure (max of +-5 bins at the LiDAR range minus the row median) barely changes with incidence
  (0.5-1.1 log units everywhere): it is dominated by noise peaks, inconclusive. A better one compares to the same
  row at random ranges.
- Next (not run yet): loss weight ~0.2 for slanted walls (> 30 deg), so the net stops being pushed to
  memorise rooms. Not "nothing": the wall is there.

### Evaluation only: model ensemble and missed near obstacles with memory
One-off `~/claude_tmp/eval_extra.py` on AI-LAB. "With memory" = a near obstacle (< 1 m) counts as missed only if
none of the last N pings reported it in its row or a neighbour row (older reports may be 5 cm/ping further, the
robot approaches). This is what a robot with a short map/Kalman memory would see.

| place | model | score | found % | range error | missed near: per ping | +-1 row | 0.5 s | 1 s |
|---|---|---|---|---|---|---|---|---|
| hallway | walkval32 | 31.2 | 63 | 40 cm | 24.8 | 22.5 | 17.1 | 14.4 |
| hallway | 64aug | 29.4 | 62 | 46 cm | 24.8 | 21.3 | 14.7 | 11.2 |
| hallway | ensemble | 31.5 | 49 | 27 cm | 26.2 | 23.4 | 18.7 | 16.6 |
| walk_11 | walkval32 | 15.6 | 38 | 48 cm | 54.1 | 45.7 | 28.2 | 17.7 |
| walk_11 | 64aug | 15.5 | 49 | 63 cm | 49.0 | 40.3 | 23.5 | 13.6 |
| walk_11 | ensemble | 14.2 | 29 | 40 cm | 58.0 | 49.9 | 34.4 | 24.2 |
| cluttered_room | walkval32 | 23.3 | 53 | 39 cm | 67.6 | 62.2 | 52.7 | 46.5 |
| cluttered_room | 64aug | 27.4 | 56 | 41 cm | 61.9 | 54.3 | 43.9 | 38.5 |
| cluttered_room | ensemble | 25.1 | 40 | 22 cm | 68.4 | 62.9 | 54.7 | 51.2 |

- **Missed near obstacles are mostly intermittent while walking:** walk_11 54% per ping -> 18% (walkval32) / 14%
  (64aug) with 1 s of memory. So the per-ping "missed" number overstates the danger; the mapping/Kalman layer
  is where the safety comes from. In the cluttered room (standing) misses persist: 47% / 39% even with 1 s.
- Ensemble (mean of walkval32 + 64aug probabilities): no better score. Averaging spreads the probabilities, more
  directions fail the sigma test: it reports less (found -15 points) but more precisely (range error 27 vs 40 cm).
  Not worth 2 networks on the Jetson.

### Is motion compensation right? (checks on walking data, `~/claude_tmp/comp_check*.py`)
- Echo strength of the old ping (3 back) at the newest ping's LiDAR wall pixels (walls 0.6-3 m, robot moved > 8 cm),
  image units (0 = row median): walk_11 newest -0.09 / old raw -0.13 / compensated -0.08 / wrong sign -0.16;
  walk_14 -0.12 / -0.16 / -0.11 / -0.22; walk_6 0.04 / 0.02 / 0.05 / 0.00; hallway -0.14 / -0.20 / -0.13 / -0.25.
  Compensated = as strong as the newest ping, wrong sign worst: **the geometry and sign are right.**
- **While walking, the wall pixel is on average no stronger than its row median.** Most LiDAR walls are not heard
  in a single ping (mirror physics); the net leans on context.
- Whole-image correlation between ping i and i-3 falls with compensation (0.54-0.56 raw -> 0.49-0.51, wrong sign
  the same): most of what repeats between pings is fixed to the robot (rig self-echo, leftover direct chirp,
  leakage pattern). Compensation aligns the weak wall echoes but smears that robot-fixed part, which the net
  probably uses (e.g. to ignore its own echo).
- So: give the net both stacks, raw (robot-fixed part aligned) + compensated (world aligned), as 7 input images
  (`ECHO_MOTION=2`, queued as rawcomp32).

### Code (local branch `experiments`, not pushed; copy on AI-LAB in `~/p7-exp`, separate from `~/p7-echolocation`)
- `echo_core.frontend.motion_compensate(images, poses)`: moves the older stacked pings into the newest ping's frame
  (turn = roll rows, move = shift each row's ranges by the far-field range change). Test in echo_core/tests.
  The robot node would call the same function with Spot's /odom (not wired yet).
- Environment switches in config.py: `ECHO_MOTION=1` (compensated) / `2` (raw + compensated), `ECHO_N_PINGS`,
  `ECHO_SEED`, `ECHO_NEAR_WEIGHT` (loss weight of obstacles < 1 m), `ECHO_SLANT_WEIGHT` (loss weight of walls hit at
  > 30 deg, needs `make_incidence.py` once: INCIDENCE_DIR/<session>.npy, done on AI-LAB, < 1 min on 30 cores).
- `ailab/after_train.sh <train .out>`: evaluate on the 3 test places + ONNX export, queued with
  `--dependency=afterok:<train job>`. `ailab/exp_chain.sh <name>` is the older login-node loop (`EPOCHS`, `TIME`).
- Robot: near-weight and slanted-weight models have the same input as walkval32, the current node runs them with
  just the new ONNX. Motion models (ECHO_MOTION) need the node changed first (motion_compensate with /odom per ping;
  the export JSON's N_PINGS_STACKED would say 7 for raw + compensated, the node must build those 7 images).
- AI-LAB pitfalls: `pip install -e echo_core` points at `~/p7-echolocation`, so a second copy needs
  `PYTHONPATH=<copy>` (exp_chain sets it). `git archive` on Windows writes CRLF: use `git -c core.autocrlf=false archive`.

### Runs 2026-12-02 (16 epochs, 32 ch, seed 0, same data as walkval32), in `~/p7-exp/machine_learning/runs/`
- base16 = walkval32 settings with 16 epochs (run 20261202-214040-32ch; motion16 is 20261202-213825-32ch).
- motion16 = the same with `ECHO_MOTION=1` (older pings moved into the newest frame).

| test score (missed near / range error) | walkval32 (27 ep) | base16 | motion16 |
|---|---|---|---|
| hallway | 31.2 | 30.8 (25.3% / 41 cm) | 29.9 (24.9% / 38 cm) |
| cluttered_room | 23.3 | 24.3 (69.5% / 37 cm) | 23.7 (68.4% / 42 cm) |
| walk_11 | 15.6 | 15.1 (57.2% / 46 cm) | 14.8 (55.9% / 44 cm) |

- **Motion compensation alone: no gain** (within ~1 point, single seed). Fits the check above: the robot-fixed
  part of the image is what repeats between pings, and moving the old pings smears it. raw + compensated is queued.
- 16 epochs reach walkval32's level: the longer schedule adds little.

### Queued 2026-12-02 ~23:10, start when the service window ends (2 x 4 GPUs at a time, in this order)
Each with `<name>_after` (evaluate + export) behind it. Code: near* in `~/p7-exp`, the rest in `~/p7-exp2`
(commit e0ba9d7; a separate copy so new code could not break the jobs already queued).
Epochs: 32 ch `--epochs 60` (~3-5 h), 64 ch `--epochs 45` (820 s/epoch, max ~10 h, fits the 12 h limit).

| name | train / after job | setting | robot node as is? |
|---|---|---|---|
| near32 | 934881 / 934882 | 32 ch, ECHO_NEAR_WEIGHT=3 | yes |
| near64 | 934883 / 934884 | 64 ch, ECHO_NEAR_WEIGHT=3 | yes |
| slant32 | 934893 / 934894 | 32 ch, ECHO_SLANT_WEIGHT=0.2 | yes |
| slant64 | 934895 / 934896 | 64 ch, ECHO_SLANT_WEIGHT=0.2 | yes |
| rawcomp32 | 934897 / 934898 | 32 ch, ECHO_MOTION=2 | no, node change first |
| seed1_32 | 934899 / 934900 | 32 ch, ECHO_SEED=1 (noise floor for walkval32) | yes |

The queue survived the service window: near32 + near64 started 2026-12-03 14:34 (reservation gone), the rest wait
on the 8-GPU limit. Epoch 1: near64 val score 26.4, near32 epoch 4 24.1 (325 / 801 s per epoch as before).
Results: `<code copy>/machine_learning/<name>_after_<job>.out` (metrics per test place), ONNX in
`runs/<run>/export/`. Compare with walkval32 (hallway 31.2, cluttered 23.3, walk_11 15.6) and with each other only
beyond the seed-1 difference. If the queue was cleared in the maintenance (`squeue --me` empty, no .out files),
submit again (near* from `~/p7-exp/machine_learning`, the rest from `~/p7-exp2/machine_learning`, PYTHONPATH to match):

```bash
export ECHO_DATA_DIR=$HOME/echo_data PYTHONPATH=$HOME/p7-exp2
sub() { name=$1; ep=$2; shift 2; t=$(env "$@" sbatch --parsable --job-name=$name ailab/train.sh --epochs $ep)
        env "$@" sbatch --dependency=afterok:$t --job-name=${name}_after ailab/after_train.sh ${name}_$t.out; }
sub slant32 60 ECHO_BASE_CHANNELS=32 ECHO_SLANT_WEIGHT=0.2
sub slant64 45 ECHO_BASE_CHANNELS=64 ECHO_SLANT_WEIGHT=0.2
sub rawcomp32 60 ECHO_BASE_CHANNELS=32 ECHO_MOTION=2
sub seed1_32 60 ECHO_BASE_CHANNELS=32 ECHO_SEED=1
#near32 / near64: same with ECHO_NEAR_WEIGHT=3, epochs 60 / 45, from ~/p7-exp with PYTHONPATH=$HOME/p7-exp
```
Not queued: 8 pings with motion, final model on train + val (do it with the winning setting).

## All model runs (AI-LAB, 2026-11-20 to 2026-12-01)

Trained on AAU AI-LAB, 4 L4 GPUs per run (torchrun), Slurm + Singularity (`machine_learning/ailab/`). All runs are
kept in `~/p7-echolocation/machine_learning/runs/` on AI-LAB (too big for git: a 64-ch model is ~125 MB).
Copied home to `machine_learning/runs/`: 20261120-094522, -105106, -120607, 20261201-072627-32ch.
Width = BASE_CHANNELS (first-stage channels): 16 = 1.9 M weights, 32 = 7.8 M, 64 = 31 M. "aug" = 2 extra
raw-audio copies of each training session (step 2 `--augment 2`: per-mic gain, dropped mic, sync jitter, temperature).

Test scores (score_pct, higher is better; missed = near obstacles < 1 m missed; err = range error):

| run | width | train data | val (picks epoch) | best epoch / ran | val score | hallway | cluttered_room | walk_11 (walking) |
|---|---|---|---|---|---|---|---|---|
| 20261120-091254 | 16 | A1_1-3, obstacle_room, movement, clean (58k pings) | A1_4 | 8 / 18 | 43.6 | 25.2 | 20.5 | - |
| 20261120-091800 | 32 | same | A1_4 | 15 / 17 (stopped by hand) | 48.7 | 26.8 | 21.1 | - |
| 20261120-094522 | 32 | A1_1-4, clean (52k) | obstacle_room + movement | 22 / 32 | 28.3 | 27.2 | 25.2 | - |
| 20261120-093921 | 64 | same | same | 19 / 29 | 30.8 | 28.5 | 25.2 | - |
| 20261120-120607 "32aug" | 32 | same + aug (155k) | same | 30 / 40 | 29.0 | 27.4 | 26.0 | 14.8 (56% missed, 65 cm) |
| **20261120-105106 "64aug"** | 64 | same + aug (155k) | same | 23 / 33 | 31.5 | 29.4 | **27.4** | 15.5 (**49%** missed, 63 cm) |
| 20261130-202422 "GIGA32" | 32 | + walk_1-14 except 11, aug (256k) | obstacle_room + movement | 18 / 28 | 28.9 | 28.2 | 24.8 | 14.4 (61%, 53 cm) |
| 20261130-210635-64ch "GIGA64" | 64 | same | same | 8 / 18 | 30.0 | 30.4 | 25.8 | 15.1 (59%, 45 cm) |
| **20261201-072627-32ch "walkval32"** | 32 | walk_1-13 except 11, aug (234k) | + walk_14 | 17 / 27 | 29.4 | **31.2** | 23.3 | **15.6** (54%, 48 cm) |
| 20261201-072627-64ch "walkval64" | 64 | same | same | 23 / 33 | 29.9 | 29.8 | 23.5 | 14.8 (57%, 63 cm) |

Threshold baseline on the same tests: hallway ~9, cluttered_room ~11.5, walk_11 ~8.

- The A1_4-validated runs' val scores (44-49%) are not comparable: A1_4 is the same building as A1_1-3, so val
  was over-optimistic while new rooms gave 20-25%. Validation moved to another room (obstacle_room + movement).
- Bigger nets help a little on the old data (64 > 32 > 16) and augmentation adds ~1-2 points. On the walking data
  64 ch no longer beats 32 ch (walkval64 is below walkval32 on hallway and walk_11).
- GIGA runs stopped early (64ch best at epoch 8): picking the epoch on standing rooms only. walkval runs put
  walk_14 in validation and trained longer, but test scores barely moved.
- walk_11 is hard for all models (~15%): walking, open areas, mostly far or glancing walls.
- Self-echo: 64aug (robot) reports a false wall at +73/+79 deg, 0.5-0.65 m, in 42-45% of pings (the "blob
  following the robot"). walkval32 does not: the walking data taught it to ignore the rig's own echo.
  Directions +140.6..+157.5 deg are never trained (LiDAR blocked by the rig), the live node should mask them.
- On the robot (Jetson, 2026-12-01): 64aug, exported to `models/echo_unet/`, TensorRT fp32 28.7 ms per ping
  (CUDA 54.6 ms). Before it: 32aug. Next candidate: walkval32 (best on hallway and walking, no self-echo blob, faster).
  64aug stays best in the cluttered room.
- Discarded: library walk 2026-11-27 (speaker silent, no 10 Hz chirp; LiDAR dead in bags 4-9), deleted on AI-LAB.
  20261120-091203 (--quick check) and -093743 (cancelled at start) are empty runs.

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

### Jetson: putting a new model on (walkval32 done 2026-12-03)

**State 2026-12-03:** `~/p7-echo-scan` runs branch `jetson-live` = main + echo_map sends only the explored
rectangle (0.05 m cells; from the old live working copy) + echo_scan reports nothing at +140.6..+157.5 deg
(never trained, LiDAR blind there). Model walkval32 (md5 a790a50, sigma 0.2 m flat as before). The old live
state is committed on branch `jetson-live-backup-20261203` (TensorRT etc.), its 64aug model copied to
`models/echo_unet_64aug_live_20261203`. The team's stopped container was renamed `p7-echolocation-team-20261130`
(only one container may be called p7-echolocation; `docker rename` back if they need it).
- Checked: 10.0 Hz on TensorRT with FASTDDS UDPv4 (no dropped pings), /echo_map 105 x 76 cells in a room.
  Standing still walkval32 and 64aug report about as much (0-12 of 64 directions per scan, same spot, run side
  by side): few reports come from the place and the strict sigma, not the model.
- Second scanner for A/B tests, without stopping the launch (audio is best effort, cannot block the recorder):
  `ros2 run p7_echo_scan echo_scan --ros-args -r __node:=echo_scan_b -r echo_scan:=echo_scan_b -p model_dir:=<dir>`
- Launch: source `/opt/rs_ws/install/setup.bash` in the same shell (not in `( )`), or realsense2_camera is missing.
- Rig test 2026-12-03 with Spot odometry: walkval32 looks better than 64aug (user). Dots lagged 1-2 s when
  turning = the map (published 1/s, a sure cell needed ~9 passing rays to clear). Map node restarted by hand with
  publish_period_s 0.2, free_logodds -0.7, max_logodds 2.0 (stale cell gone in ~0.3 s): snappier. Not yet in
  live.launch.py. `/echo_scan_loose` (training thresholds 0.3 m + 0.05/m) reports ~15-19 directions vs ~11 but
  takes in a lot of junk (user): strict 0.2 m stays. Kept running for the study advisor. Foxglove whitelist is now
  `/echo_scan.*`; layout `src/p7_echo_scan/foxglove_layout_compare.json` (branch jetson-live).
- 2026-12-03 afternoon (new place, smoke test): the map stayed empty because Spot's odom had Spot at (-36, 103) m,
  outside the 100 m grid centred on the odom origin (Spot's odom starts where Spot booted). echo_map now centres
  the grid on the first pose (Jetson commit 926f264), and live.launch.py has the snappy map settings (8c3b387).
  Reset the map = restart echo_map: kill its PID (`docker exec p7-echolocation pgrep -f lib/p7_echo_scan/echo_map`), then
  `docker exec -d p7-echolocation bash -c 'source ... && ros2 run p7_echo_scan echo_map --ros-args -p size_m:=100.0
  -p publish_period_s:=0.2 -p free_logodds:=-0.7 -p max_logodds:=2.0'`. Jetson hotspot address is now 192.168.50.101.
  Spot's odom z also drifts (mic_array at z -1.4 m there): the map drawn at z 0 covered the scan dots in the top
  view. The map is now drawn 2 cm under the robot's latest height (Jetson commit after 926f264).
  Smoke-room bag: `rosbags/smoke_20261203_1` (team topics + /odom + /echo_scan, /echo_scan_loose, /echo_map; Spot
  cameras sent nothing: "System cannot generate image data", RealSense colour off). 685 s, complete: 6824
  echo scans (10 Hz), 6842 LiDAR scans, 64133 audio blocks (94 Hz), odom, temperature. User: "a fantastic test".
- Motion models on the robot (2026-12-03, laptop branch jetson-live f3d4257, not on the Jetson yet): echo_scan reads
  MOTION from the export JSON (5_export writes it since 93d8136; ~/p7-exp's older code names it MOTION_COMPENSATE,
  its 5_export patched by hand), subscribes /odom and moves the older pings as in training. Replay of walk_11 with
  motion16 on AI-LAB (CPU job, `p7_echo_scan.replay_bag` with --session/--processed): live /odom pose per ping =
  training pose exactly (0.0 cm, 0.00 deg). rawcomp32 can go on with just the model copy once this is pushed.
- Live sync vs training sync (same replay): the live warm-up builds per-mic templates from the first 30 pings, and
  some mics lock on a side peak for good (walk_11 mic 3 +19 samples, walk_14 mics 2/4/5 +11/+18/-87). From 100
  pings: all within +-4. **But it does not matter**: scored against the LiDAR (replayed live scans vs the processed
  targets), warm-up 30 / 100 / 300 give the same results (walk_11 reports right 47.9 / 47.2 / 47.7%, walk_14
  71.0 / 71.2 / 71.9%, near found within 1 point). Image correlation with training also barely moves (0.93-0.97).
  The net copes with one or two mis-synced mics (mic-drop and sync-jitter augmentation). FIRST_TEMPLATES stays 30.
  The numbers above are motion16. Live-chain baseline for walkval32 (the robot model) queued as CPU job 935024:
  `~/claude_tmp/walkval32_replay_<job>.out`; scoring script `~/p7-live/src/p7_echo_scan/p7_echo_scan/replay_dbg.py`
  (replay_bag + per-mic offsets + "vs LiDAR" line, AI-LAB only). Score new models the same way before the rig.
  walkval32 live replay: walk_11 reports right 46.9%, obstacles found 18.4%, near found 44.0%; walk_14 67.0 / 42.1 / 69.0.
- **near32 result (2026-12-03, run 20261203-143608-32ch, early stop at epoch 27, best val 29.3)**: test score
  hallway 31.0 / cluttered_room 26.1 / walk_11 14.4 (walkval32 31.2 / 23.3 / 15.6), missed near 25.0 / 67.2 / 58.3%
  (base16 25.3 / 69.5 / 57.2). Val showed 3-5 points fewer missed near obstacles; on the test places it is within
  noise. Wait for seed1_32 before calling it. ONNX exported (export/), live replay queued as near32_replay.
- **Results 2026-12-03 evening** (test score / missed near; range error cm), hallway, cluttered_room, walk_11:
  slant32 (run 20261203-171444-32ch, ~/p7-exp2) 29.3/26.7, 23.5/69.5, 13.4/62.3; range 33/34/38 (best).
  rawcomp32 (20261203-191145-32ch, ~/p7-exp2, JSON MOTION 2) 30.5/25.7, 24.4/67.4, 15.4/53.4 (fewest missed walking).
  near64 trained (best val 30.9, highest so far), its after job died on ailab-l4-04 ("unknown userid", cluster
  side): resubmitted with --exclude=ailab-l4-04 (job 935086).
- Live replay through the robot code (reports right / obstacles found / near found, walk_11 test | walk_14 val):

| model | walk_11 | walk_14 |
|---|---|---|
| walkval32 (robot) | 46.9 / 18.4 / 44.0 | 67.0 / 42.1 / 69.0 |
| near32 | 46.9 / 16.7 / 39.6 | 67.7 / 40.2 / 69.2 |
| slant32 | **55.8** / 15.7 / 39.4 | **74.4** / 37.1 / 64.7 |
| rawcomp32 | 48.8 / 18.4 / **44.6** | 68.4 / 42.0 / **71.0** |
| motion16 | 47.9 / 17.0 / 41.1 | 71.0 / 41.9 / 69.7 |

  Same picture as offline: slant32 = fewer but much more trustworthy reports (+7-9 points right), finds less;
  rawcomp32 = as good or slightly better than walkval32 on everything; the robot's MOTION 2 path works live.

### Results 2026-12-04 (all queued runs done; test score / missed near, hallway, cluttered_room, walk_11)
- **Noise floor**: seed1_32 (walkval32 settings, seed 1, run 20261203-212941-32ch) 28.4/29.3, 22.5/71.2, 14.7/57.7
  vs walkval32 31.2, 23.3, 15.6 and base16 30.8/25.3, 24.3/69.5, 15.1/57.2: **a re-run moves scores up to ~3
  points and missed near ~2-4 points.** Only bigger differences count.
- **slant64** (run 20261203-184029-64ch, ~/p7-exp2): 31.6/23.8, 24.9/68.2, **16.1/50.8**. Best score on all three
  places, walk_11 missed near ~6.5 points under the baseline: beyond noise. Range error 42/40/53 cm (no gain,
  unlike slant32), false alarms 31/22% (as baseline). Robot node as is.
- near64 (run 20261203-143608-64ch, ~/p7-exp): 31.5/26.1, 23.7/73.8, 14.5/58.4: no gain. **Near weight: dropped.**
- False alarms (hallway / walk_11): slant32 19.8 / 9.9 (baseline ~31 / 15-19), rawcomp32 28.2 / 13.3, near32 31.0 / 14.9.
- Live replays (reports right / found / near found): slant64 walk_11 45.1 / **20.0 / 46.8**, walk_14 66.8 / **44.1 / 72.0**
  (most found of all); seed1_32 44.7 / 17.5 / 39.8 and 65.4 / 40.3 / 66.1 (live noise ~4 points in near found
  vs walkval32); near64 52.0 / 16.9 / 40.6 and 72.6 / 41.5 / 70.7.
- **For the rig: slant64 first** (just the model copy), rawcomp32 second (needs the node with MOTION support).
- Queued 2026-12-04 05:55 (GPUs were idle, from ~/p7-exp2, --exclude=ailab-l4-04): rawslant64 935099 / 935100
  (64 ch, ECHO_MOTION=2 + ECHO_SLANT_WEIGHT=0.2: the two winners combined, ~noon) and rawcomp32_s1 935101 / 935102
  (rawcomp32 with ECHO_SEED=1: is its walking gain real? ~09:00).

### Flat walls drawn as arcs (user, 2026-12-04): measured, no cheap fix
- Cause: a wall is a mirror at 7 mm, only its square-on foot point echoes, and that echo leaks into the
  neighbouring directions at the same range = an arc around the robot (true range there d/cos theta).
- Measured in the live replays with the LiDAR incidence angle per direction (make_incidence; files line up with the
  processed pings, 126 sessions checked). Walls hit square-on (< 15 deg): 66-91% of reports right, arc ~0.5%.
  Slanted (30-60 deg): 40-62% right, 23-34% too near, **8-13% of the reports exactly at the square-on distance**
  (|pred / true - cos theta| < 0.1). Grazing (> 60 deg): 16-23% right, 43-70% too near. Same in all models:
  walkval32, slant64, slant32, rawcomp32. The slant weight only makes fewer slanted reports, not fewer arcs.
- Geometric post-filter tried (replay_dbg drop_arcs: a run of neighbouring reports at the same range within
  3-5 cm keeps only its middle +-1-2 directions): **worse everywhere**. walkval32 walk_11 near found 44.0 -> 39.3
  (best setting) / 32.8, walk_14 69.0 -> 62.4 / 51.7; arc share on slanted walls unchanged (10.6%). Same-range
  runs are mostly real walls seen nearly square-on and close obstacles; the arc reports are not in long
  same-range runs (gaps or a few cm of spread break them). Matches the earlier live_check_1 result
  (flat-wall leakage filter lowered the score). Do not retry.
- What does work against arcs: the map with motion (an arc moves with the robot, a wall stays).
- Per 15 deg band (live replay, reports right walk_11 / walk_14, walkval32; slant64 the same within 3 points):
  0-15: 69 / 87%, 15-30: 63 / 82%, 30-45: 46 / 69%, **45-60: 29 / 40%**, 60-90: 22 / 16%. Arc reports 0.3-0.5%,
  3-4%, 9-10%, 9-12%, 9-12%. Past 45 deg most reports are wrong; 45-90 holds about half of all arc reports.
- **Training-label test queued**: `ECHO_NOTHING_ABOVE_DEG=45` (config.NOTHING_ABOVE_DEG, data.py, commit 4b43648 on
  experiments): walls hit at more than 45 deg get the label "nothing" in training only (15% of the training wall
  labels; > 60 deg would be 5.3%). Checked on the real data (~/claude_tmp/nothing_check.py): only those labels
  change, val untouched. Run nothing45_32 (32 ch, 60 epochs) 935129 / 935130 from ~/p7-exp3. Judge it by the
  band replay (arc share and right % per band) and near found, against walkval32 / seed1_32.

### rawcomp32 seed 1 (2026-12-04): the walking gain does not hold
rawcomp32_s1 (run 20261204-055348-32ch, ~/p7-exp2, best val 26.5): test 28.3/27.7, 22.3/67.4, 14.2/**60.5**
(score / missed near). Seed 0 had walk_11 missed 53.4. The two seeds differ by 7 points, so rawcomp32's 4-point
walking gain was noise. **Raw + compensated stack: no proven gain**; slant64's lead is also from one seed only.
Queued slant64_s1 (ECHO_SEED=1, otherwise slant64) 935131 / 935132 from ~/p7-exp3, starts when rawslant64 ends (~noon), ~6 h.

### Results 2026-12-04 midday (test score / missed near, hallway, cluttered_room, walk_11)
- **nothing45_32** (run 20261204-091319-32ch, ~/p7-exp3, best val 29.3): 31.4/24.4, 23.3/69.6, 15.0/56.0;
  range error **33/33/41 cm** (baselines 40-43/37-42/46-51), false alarms hallway / walk_11 **22.7 / 12.7%**
  (baselines 28-31 / 13-19). Same score and misses as the baseline, clearly more precise: the slant32 precision
  gain without its score loss. Band replay (live, vs walkval32): reports right 52.2 / 73.6% (walkval32 46.9 /
  67.0) on walk_11 / walk_14, and higher in every band below 45 deg (walk_11 0-15: 73 vs 69, 15-30: 67 vs 63,
  30-45: 53 vs 46). Reports on walls past 45 deg -39%, arc reports -25% / -10% in total (most arcs are at 30-45 deg,
  unchanged labels). Found 16.9 / 38.7% (vs 18.4 / 42.1), near found 41.8 / 68.0 (vs 44.0 / 69.0, within noise).
  **More trustworthy scan, arcs reduced but not removed**; the map with motion stays the main cure.
- rawslant64 (run 20261204-055348-64ch, ~/p7-exp2): 29.5/26.2, 25.4/66.1, 14.8/60.4: no gain, dropped.
- Queued nothing45_64 935220 / 935221 (64 ch, ECHO_NOTHING_ABOVE_DEG=45, from ~/p7-exp3, ~6 h): the label change
  on the bigger net, the likely final model if slant64_s1 confirms that 64 ch helps.

### Results 2026-12-04 evening: slant64 seed 1 and nothing45_64 (score / missed near, range error)
- **slant64_s1** (run 20261204-102656-64ch, ~/p7-exp3, best epoch 6): 31.3/25.7, 23.8/72.6, 14.6/61.2; range error
  36/38/42 cm. slant64 seed 0 was 31.6/23.8, 24.9/68.2, 16.1/50.8: **its lead does not repeat**, walk missed 61%
  is worse than walkval32 (54%). Same story as rawcomp32: single-seed wins on walk_11 are noise.
- **nothing45_64** (run 20261204-132216-64ch, ~/p7-exp3, best epoch 10): 30.8/23.8, 25.3/68.7, 15.2/55.0; range
  error **35/34/44 cm** (walkval32 40/39/48), false alarms 26.0 / 17.3%. Score and misses equal to walkval32.
- **Conclusion of the experiment week:** no setting beats walkval32 on score or missed near beyond the seed spread
  (~3 points). The one effect that repeats across two nets (nothing45_32 and _64) is **precision**: range error
  -5 cm, fewer false alarms, fewer arc reports live. walkval32 stays on Spot for the exam; nothing45 is the
  "something new" candidate, to be A/B'd live on Spot.
- Pitfalls: pushing to the Jetson's checked-out branch moves the branch but not the files: run
  `git checkout HEAD -- src` there after a push. `pkill -f <pattern>` inside `bash -c "...<pattern>..."` kills its own shell.
- Memory over pings: /echo_map (log-odds, odometry) is that layer; on walk_11 1 s of memory cut missed near
  obstacles 54% -> 18%, so judge the rig by the map, not single scans. Needs Spot odometry when walking.

- `ssh gr762@192.168.1.101`, only reachable when the robot is on. Teammates share it: check `who` first.
- It runs the `machine-learning` branch, maybe with uncommitted live changes (echo_scan acceptance thresholds,
  model files): read `git status`/`git diff` before pulling, don't lose them.
- walkval32 is in `models/echo_unet/` on main and machine-learning (31 MB). Back up the current model (64aug) first.
- TensorRT rebuilds its engine on the first start with a new model (~25 s). Then check it holds 10 Hz.
- Since the 2026-12-01 merge, docker-compose sets `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` (Jensen: host tools like
  rviz2 couldn't read the container's shared memory). `/recordings` now goes over UDP inside the container
  instead of shared memory: watch for dropped audio or a slower echo scan.
- Spot odometry now comes from Jensen's `spot_odometry_publisher` (started by the data-collection launch that
  `live.launch.py` includes); `spot:=false` turns it and the Spot cameras off. It no longer retries until Spot answers.
- After every Jetson boot, pin 33 (speaker trigger) must be made an output: `sudo busybox devmem 0x2434040 w 0x4`.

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
- 2026-11-20: training moved to AI-LAB. hallway added as test, validation moved off A1_4. 16/32/64-ch and
  augmented runs; 64aug (20261120-105106) best, put on the robot.
- 2026-11-30: data_30_11_2026 walking data (walk_1-14, glass seconds dropped) added. GIGA32/64 runs.
- 2026-12-01: walk_14 moved to validation, walkval32/64 runs. walkval32 best on walking and hallway, no self-echo blob.
- Old data on the previous PC: inno bags in C:\Users\thor2\echo_data (17,401 pings, forward speaker), test bags in
  C:\Users\thor2\echo_test and echo_test10.
