# Echolocation machine learning

This folder trains the neural network that turns one ultrasonic ping into a LiDAR-like 2D scan. The robot can then keep navigating when the LiDAR or cameras fail.

A transducer in the centre of a ring of seven microphones sends an ultrasonic chirp (most energy 40-55 kHz) every 100 ms, and the microphones record the echoes. The fixed signal-processing front-end in `echo_core/` (matched filter, beamforming, range = speed of sound x time / 2) turns each ping into an image of 64 directions x 512 range bins. The network learns which bright spots in that image are real obstacles and which are ghosts (echoes that bounced off several surfaces), noise or beamforming artefacts. For each direction it gives a range and an uncertainty (sigma), which a Kalman filter uses later.

A 2D LiDAR is recorded at the same time. It is used only during training, as the correct answer.

All settings live in `config.py`, each with a comment and a unit. The image grid (directions and range bins) is the exception: it is defined once in `echo_core/config.py` and imported, so training and the robot always agree.

## Installation

Python 3.10 or newer. From inside this folder:

```
pip install -r requirements.txt
pip install rosbags matplotlib onnx onnxruntime pytest
```

The first line also installs `../echo_core`. The second line is optional. Each package is needed by one step only, and that step tells you if it is missing.

Data goes in `/data` by default (the Docker mount point). To use another folder, set `ECHO_DATA_DIR`, for example `export ECHO_DATA_DIR=~/echo_data` (Linux) or `$env:ECHO_DATA_DIR = "C:\echo_data"` (Windows PowerShell).

## Steps

Run each step from inside this folder, in order. Put one ROS 2 bag per recording session in `$ECHO_DATA_DIR/raw_bags/`, for example `raw_bags/lab_01/`, and fill in the location names in `config.py`.

| Step | Command | Produces |
|---|---|---|
<<<<<<< HEAD
| 1 | `python 1_convert_bags.py` (options: bag folders, `--location`, `--temperature-c`) | One session file per bag in `$ECHO_DATA_DIR/sessions/`. **Not tested yet**: needs real bags. |
=======
| 1 | `python 1_convert_bags.py` (options: bag folders, `--location`) | One session file per bag in `$ECHO_DATA_DIR/sessions/`. Reads the `/recordings` stream and `/temperature`, cuts one ping per chirp. `/scan`, `/odom` and `/tf_static` are optional, but training needs `/scan`. Tested on the anechoic bags. |
>>>>>>> 854fe103c699c3f48e062fe77b3dbf07ab76bab3
| 2 | `python 2_make_dataset.py` | One processed file per session in `$ECHO_DATA_DIR/processed/v1/`. **Not tested yet**: needs real session files. |
| 3 | `python 3_train.py` (add `--quick` to check that it runs) | `runs/<timestamp>/` with `best.pt`, `last.pt`, `log.csv` and a copy of `config.py` |
| 4 | `python 4_evaluate.py` (or `python 4_evaluate.py runs/<timestamp>`) | Model and baseline metrics printed side by side, `metrics.json`, example plots in `plots/` |
| 5 | `python 5_export.py` (or `python 5_export.py runs/<timestamp>`) | `runs/<timestamp>/export/echo_unet.onnx` and `echo_unet.json` for the ROS node |

Steps 4 and 5 use the newest run when no run folder is given.

Tests: `python -m pytest tests`

### Train, validation and test split

Data is split by recording location (`TRAIN_LOCATIONS`, `VAL_LOCATIONS`, `TEST_LOCATIONS` in `config.py`), never at random. Pings 0.1 s apart are near-duplicates, so a random split puts copies of training pings in the test set and the model looks better than it is in a new room. Use at least 4 locations: two or more for training, one for validation, one for testing.

## What to do when

**"No module named 'echo_core'"**: run `pip install -r requirements.txt` from inside this folder. It installs `../echo_core`.

**"... was made with a different ... than echo_core/config.py"**: the image grid changed after the processed files were made. Set a new `PROCESSED_VERSION` in `config.py` and run step 2 again.

**Step 3 prints "Device: cpu" on a machine with an NVIDIA GPU**: the installed PyTorch has no CUDA support. Check with `python -c "import torch; print(torch.cuda.is_available())"`. Install the CUDA build of PyTorch with the command from pytorch.org for your CUDA version. Training also works on the CPU, only slower.

**"CUDA out of memory"**: lower `BATCH_SIZE` in `config.py`, for example to 16 or 8. Close other programs that use the GPU (`nvidia-smi` lists them).

**Validation loss is not improving**:
- Check that training loss falls. If it does not, lower `LEARNING_RATE` (try 3e-4) and check the data with the plots from step 4.
- If training loss falls but validation loss does not, the model is memorising the training rooms. Record more locations, or add raw-audio augmentation in step 2 (see the comment in `2_make_dataset.py`).
- Check that targets and images line up: in the step 4 plots, the white target dots should sit on bright lines in the input image. If they are shifted, the transform between `laser` and `mic_array` in `/tf_static` or the timing is wrong.
