# Ping detector: design notes

Status: **Phase 1 done**, an offline Python tool for the WAV dataset. It is
the **reference** for the real-time C++ node (Phase 2, done; see
[chirp_detector.md](chirp_detector.md)), which gives identical results.
Code: [`src/p7_ping_detector/`](../src/p7_ping_detector/).

## 1. What it does

Every WAV file → a list of pings (chirps). For each ping it gives:

- **where it starts**, as a sample index with sub-sample precision
- **how clean the detection is**: SNR, match, sidelobe ratio, clipping, and the interval since the previous ping

"Ping" here means the **direct path**, the sound that travels straight from
the speaker to the microphone. Echoes come later and are not separate pings.

The detector is a plain Python library and doesn't import ROS: audio blocks go
in, detections come out. The command-line tool is a thin layer around it. The
C++ node (`p7_chirp_detector`) is a line-by-line port of it: **change both
together** and re-run the comparison (chirp_detector.md, section 7).

## 2. Hardware facts that shape the design

| Fact | Consequence |
|---|---|
| AudioMoth, 384 kHz, 16 bit, own clock per device, USB latency of a few ms | Microphones are not synchronised. **Each ping's detected direct arrival is time zero**, per microphone. |
| Speaker: SensComp Series 7000, electrostatic, loudest at 55–62 kHz, −23 dB at 20 kHz, −11 dB at 100 kHz, **17° beam** with side lobes | The ping's shape **depends on direction**: a template made on-axis matches off-axis pings worse (match 0.4–0.7 against 0.9–1.0). With 7 microphones we will probably need a template per microphone. |
| Driver: ATmega328 with its internal RC clock, MOSFET, SensComp 6500 transformer, square-wave drive | The ping has harmonics. RC-clock drift could change the ping slightly over time and temperature, so templates should be rebuilt and checked now and then. |
| Trigger: Jetson GPIO (Linux timing) | The ping interval jitters by about **±1 ms** (measured). Never assume a perfect period. |
| Acoustic lab, no outside sounds | Every steady tone comes from our own setup. Their sources are unknown. |

## 3. What the dataset shows

The dataset is 22 WAV files in `recordings/`. Results are from `ping_detect run recordings/`.

| Files | Pings | Result |
|---|---|---|
| `quiet_1s*` (5 files × 60 s, acoustic lab) | 300 | **All 300 found**, 295 without flags. SNR 24–62 dB, depending on how the mic and speaker face each other. |
| `quiet_off*` (3 files, transmitter off) | 0 | **0 false detections**. The largest noise peak is about 15 dB above the noise floor; the threshold is 20 dB. |
| `pings*.wav` (6 older 5 s files) | 30 | All found, but flagged `low_match`: **they use a different ping** (see below). |
| `test_exclusive`, `test_mme` | 0 | Different ping/setup. `test_mme` probably went through the Windows 48 kHz mixer. |
| `*_reference.wav` | n/a | Excluded. These are 52 ms averages made by `recordings/pingcheck.py reference` (2 ms before + 50 ms after the ping). |

Findings compared with the first analysis of `pings.wav`:

- **Ping interval:** median 1.000 s, deviation −1.13 to +0.79 ms (std 0.38 ms).
  That's larger than the 0.3 ms first seen. → Using each ping's direct path as
  time zero is required.
- **Clipping:** only in the older `pings.wav`/`pings2.wav` (and `test.wav`).
  No quiet-room file comes close (the highest peak is 6% of full scale).
- **Steady tones:**
  - 44.5 kHz appears only in older recordings (`pings`, `pings2`, `test_exclusive`).
  - 61.4 kHz is in several older files.
  - 95/96/97 and 191 kHz are in **all** files, including "transmitter off", so
    they don't come from the driver board. The bandpass removes them.
- **Two different pings.** The quiet-room ping is a 0–1 ms burst (about
  90 → 45 kHz) followed by a slower sweep at 1.7–5 ms (60 → 40 kHz), centred at
  48 kHz. The older 5 s files have a continuous 50 → 20 kHz sweep centred at
  31 kHz. The two match each other with only about 0.35 similarity, and the
  older files don't agree well with each other either. **A template belongs to
  one transmitter setup.**
- **Ghost peaks:** in clean quiet-room pings, the detector output for
  0–5.5 ms after the peak follows the template's own autocorrelation within a
  few dB (checked with a residual plot that was later removed from the tool). The biggest ghost is at **±2.65 ms
  (−12 dB)**: the burst and the later sweep resemble each other.

## 4. Processing chain, step by step

All steps run **block by block** (4 s blocks by default). A file split into
blocks of any size gives the same detections (this is tested), which is
exactly how the live node will receive audio.

### Step 1: Filtering (`preprocess.py`)
- **Bandpass 20–70 kHz** (Butterworth, order 4 → 8). It keeps the ping band
  and removes DC, audible noise and the 95/190 kHz tones. A bandpass has zero
  gain at 0 Hz, so no separate DC-removal step is needed.
- **Notches at 44.5 and 61.45 kHz** (Q = 30, about 1.5–2 kHz wide). They are
  narrow and cut out steady tones. They cost a little ping energy, so they're
  configurable (`filter.notch_hz`).
- **Causal (forward-only) filtering, with the filter state carried between
  blocks.** A real-time C++ node can only filter forwards, so Python does the
  same and both give identical numbers. A causal filter delays the signal
  slightly (9.3 samples at 48 kHz). That delay is stored in the template and
  subtracted, so reported positions refer to the raw file.

### Step 2: Matched filter (`detect.py`)
Slide the template along the filtered signal and measure at every position
how much the signal looks like the template ("cross-correlation").
- This is done with the **FFT**, which is much faster than a loop.
- The template is made **complex** (its "analytic" form). The magnitude of
  the complex result is then directly the **envelope**: a smooth curve without
  the 50 kHz oscillation. Taking the peak of the raw oscillating output instead
  could jump by one cycle (7.7 samples, about 7 mm).

### Step 3: Noise floor
The median of the envelope over 0.5 s windows. The median ignores the pings,
because they take up under 1% of the time. Each sample is compared with the
**previous** window's floor, so the decision never depends on how the audio
was split into blocks.

### Step 4: Picking the direct path
1. Find the first point where the envelope is 20 dB above the floor.
2. Take the highest point within the next **6 ms**. This window must be at
   least as long as the template, because the template's sidelobes *before*
   the peak (the −12 dB ghost at −2.65 ms) cross the threshold first.
3. **Sub-sample position:** fit a parabola through the peak sample and its two
   neighbours and take the top of the parabola. On synthetic data the
   ping-to-ping error is under 0.01 sample.
4. **Match check:** the envelope peak divided by the signal energy under the
   template (1 = looks exactly like the template, 0 = nothing like it). A
   candidate with match < 0.2 is **skipped**, and the search continues without
   a hold-off. This stops loud bursts from hiding the real ping. In `pings.wav`,
   a noise burst produced 33 such candidates (match ≤ 0.11), and the real ping
   right after it was still found.
5. **Hold-off:** after a ping, ignore 0.7 s (its echoes).
6. **When a ping is decided:** only once the envelope is known up to
   6 ms (search) + 5 ms (sidelobe window) after the first crossing, so the
   peak-to-sidelobe ratio is always measured over the full window. (Before
   this fix, small blocks could cut that window short; found by the C++
   validation.)

### Step 5: Where the ping "starts"
The template stores an **onset sample**: the first point where its envelope
reaches −20 dB of its peak. The reported `sample_pos` is where that sample lands
in the recording. Two things to keep in mind:
- The onset is that of the **filtered** ping. The real ping starts near
  90 kHz, above the bandpass, so the filtered onset comes a little after the
  very first sound. For time zero this doesn't matter, as long as every ping
  uses the same template (a constant offset cancels).
- With a different template (another mic or setup), the offset may be
  different. Compare times only within one template, or calibrate.

## 5. Quality flags (`quality` column)

| Flag | Meaning |
|---|---|
| `ok` | no problems |
| `low_snr` | peak < 25 dB above the noise floor |
| `low_match` | match < 0.5. The ping doesn't look much like the template: wrong template for this setup, a different angle, or an echo overlapping. |
| `low_pslr` | peak-to-sidelobe ratio (0.2–5 ms after the peak) < 3 dB. Something nearly as strong as the direct path follows it closely. |
| `clipped` | ≥ 2 raw samples at ≥ 99.9% of full scale near the ping. The ping's shape is distorted. |
| `interval_short` / `interval_long` | the interval since the previous ping differs from 1.000 s by more than 5 ms |
| `missed_before` | the interval is about n × the period: the `missed_before` column says how many pings were probably missed |
| `near_edge` | the ping is cut off at the start or end of the file |

## 6. The template (`template.py`, `build.py`)

`ping_detect build-template FILE...` finds pings, keeps the unclipped ones,
**aligns them to a fraction of a sample**, averages them, crops 5.5 ms
(0.5 ms before the onset), tapers the ends and normalises it.
- Alignment uses cross-correlation with the current average plus a parabola,
  then shifts each ping in the frequency domain (a delay is a phase that grows
  linearly with frequency).
- Averaging N pings lowers the noise by 10·log10(N) dB: 57 pings → about 18 dB.
- Pings that don't look like the average (correlation < 0.9) are dropped.

`templates/ping_template_v1.npz` was built from `recordings/quiet_1s.wav`
(57 of 60 pings). It also stores its onset sample, the filter delay, the
centre frequency (48.0 kHz) and the filter settings it was made with. The
detector **refuses** a config whose filter settings differ from the
template's, because then the template no longer matches. A picture of the
template is saved next to it (`ping_template_v1.png`).

`build-template` also writes `ping_template_v1.yaml` for the C++ node: the
template, its complex version, the filter coefficients and the filter's start
state, all as full-precision numbers, so C++ never designs filters itself.
For an existing `.npz`, `ping_detect export-template` writes it. A test checks
that the shipped `.yaml` matches the shipped `.npz`.

## 7. Plots (`ping_detect plot FILE` or `run --plot`)

| File | Shows |
|---|---|
| `*_1_signal.png` | raw → filtered signal; zoom on one ping |
| `*_2_spectrogram.png` | spectrogram of the raw signal, first 3 s of the excerpt (`plot.spectrogram_s`): pings show as vertical lines, steady tones as horizontal lines; detected pings, band edges and notches are marked |
| `*_3_matched.png` | matched-filter envelope in dB above the noise floor (upper edge only), the area below the threshold greyed out, each ping numbered with its time, SNR and match (green ok / red with warnings), rejected candidates (grey ✕); below it, a zoom on one ping showing the first threshold crossing, the 6 ms search window and the chosen peak |

## 8. Usage

```bash
# from the repo root, nothing installed:
export PYTHONPATH=src/p7_ping_detector
python3 -m p7_ping_detector run recordings/ --out results/          # CSVs + summary
python3 -m p7_ping_detector run recordings/quiet_1s.wav --plot      # + plots
python3 -m p7_ping_detector plot recordings/pings_book.wav --ping 2 --seconds 3
python3 -m p7_ping_detector build-template recordings/quiet_1s.wav --out my.npz   # + my.yaml
python3 -m p7_ping_detector export-template                          # .npz -> .yaml for C++
python3 -m p7_ping_detector run recordings/pings3.wav --template my.npz

# inside the Docker container (not on the host):
colcon build --packages-select p7_ping_detector && source install/setup.bash
ros2 run p7_ping_detector ping_detect run recordings/
colcon test --packages-select p7_ping_detector     # unit tests + flake8/pep257
```

Outputs:
- `detections.csv`: one row per ping. Columns: `file, ping_index, sample_index, sample_pos, time_s, snr_db, match, pslr_db, clipped, clipped_samples, interval_samples, interval_ms, missed_before, quality`
- `file_summary.csv`: one row per file
- `dataset_summary.json`: totals, flag counts and interval statistics

All parameters are in [`config/ping_detector.yaml`](../src/p7_ping_detector/config/ping_detector.yaml).

## 9. The C++ port and two fixes it found

The real-time node in `src/p7_chirp_detector` ports this detector line by
line; see [chirp_detector.md](chirp_detector.md). Validating it against this
Python version found two bugs **in the Python version**, both fixed:

- **Clipping checked the wrong audio.** After a ping, the raw-audio buffer
  could be trimmed past its own end, so the next pings' clipping check read
  audio from up to 0.7 s earlier. It only happened when a ping was decided
  less than 0.7 s before the end of a block: with 4 s blocks, the last ping of
  `pings.wav` was wrongly "not clipped"; with 20 ms blocks almost every ping was.
- **PSLR measured on a cut-off window** with small blocks (see step 4.6).

Both are covered by tests now (results identical for every block size), and
`results/` was regenerated: `pings.wav` now has 5 of 5 pings clipped.

## 10. Open points

- Template per **microphone and direction**, since the speaker is directional.
  The match drops to about 0.4–0.7 when the mic or speaker faces up.
- Templates for the older `pings*.wav` setups, if those files are still needed.
  Each file seems to have its own ping.
- **Echo detection** (next task): subtract the scaled template autocorrelation
  (measured − expected ghost pattern = "residual") instead of ignoring 0–5 ms. That zone can contain
  real near echoes.
- Where the 44.5 kHz and 61.4 kHz tones come from. Are the notches still
  needed with the current setup?
- Why the transmitter's ping has two parts (burst + sweep) 2.65 ms apart, and
  whether it should. The −12 dB ghost it creates limits how weak a near echo
  can be and still be seen.
