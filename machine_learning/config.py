#All settings for steps 1-5. Step 3 copies this file into each run folder.
import math
import os

#Image grid, defined once in echo_core/config.py so training and robot agree
from echo_core.config import (
    BEAMS_PER_ROW, DIRECTION_MIN_DEG, DIRECTION_STEP_DEG, FACING_DEG, N_DIRECTIONS, N_MICS, N_RANGE_BINS,
    PING_WINDOW_S, RANGE_MAX_M, RANGE_MIN_M, SAMPLE_RATE_HZ,
)

#Paths
DATA_DIR = os.environ.get("ECHO_DATA_DIR", "/data")  #data root, /data is the Docker mount
RAW_BAG_DIR = os.path.join(DATA_DIR, "raw_bags")  #ROS 2 bags, input to step 1
SESSION_DIR = os.path.join(DATA_DIR, "sessions")  #one .h5 per recording, from step 1
PROCESSED_VERSION = "v6"  #bump when echo_core or the labels change, keeps old data reproducible. v6: LiDAR-blind directions masked
PROCESSED_DIR = os.path.join(DATA_DIR, "processed", PROCESSED_VERSION)  #network inputs, from step 2
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")  #checkpoints, logs, exports

#Derived from the grid
NOTHING_CLASS = N_RANGE_BINS  #class 512 = nothing within range, so 513 classes per direction
RANGE_BIN_M = (RANGE_MAX_M - RANGE_MIN_M) / N_RANGE_BINS  #range bin width, m (about 9.5 mm)
N_SAMPLES_PER_PING = round(SAMPLE_RATE_HZ * PING_WINDOW_S)  #audio samples per mic per ping (19200)

#Labels
SECTOR_HALF_WIDTH_DEG = 180.0  #directions outside are masked. Cone mode hears all round; forward-mode data: 30
BLOCKED_M = 0.35  #LiDAR return closer than this masks the direction: a robot part (A1: something at 145-155 deg, 7 or 30 cm) blocks the view
BLIND_FRACTION = 0.8  #more than this share of a direction's beams without return masks it. Speaker poles hide ~10% of beams;
#0.8 masks the 2 fully hidden A1 directions and keeps partly hidden ones, whose other beams still see the wall
TARGET_SIGMA_M = 0.02  #width of the soft target around the true range at 0 m, m
TARGET_SIGMA_PER_M = 0.0325  #plus this per metre of range: 2 cm at 0 m, 15 cm at 4 m
GLASS_MARGIN_S = 1.0  #drop pings this close to a second marked as glass in <bag>.window_labels_per_second.json, s
MAX_PAIR_GAP_S = 0.06  #drop pings with no LiDAR scan within this time, s. Over half the 10 Hz scan period: chirps sit ~45 ms from a scan
ASSUMED_TEMPERATURE_C = 20.0  #used when a session has no temperature, deg C

#Split by location, never randomly: pings 0.1 s apart are near-duplicates.
#Fill in with the location names of the recordings, e.g. ["lab", "corridor"].
#Building A1 (cone, 2026-11-12), standing_still_<series>_<n>: location A1_<series>.
#my_bags (2026-11-13): with2obstecle, with3obstecle and 10_1 = obstacle_room, movement = movement (robot walking),
#clutteredRoom = cluttered_room, kept as the never-trained test room.
#Old forward-mode inno split: train room1,2,4,5,mixed, val room6, test room3.
#rosbags_2026-11-19: moving/standing_clean<k>obj_<series>_<n> = clean_<series> (with /odom), moving_hallway_4 = hallway.
#Val must be another room than training: with val A1_4 (same building as A1_1-3) val said 44%, new rooms 20-25%.
#movement was recorded in the obstacle room, so they stay together.
#data_30_11_2026 (Spot walking to and through the library, glass seconds dropped in step 1): continuous_<n>_<k> = walk_<n>.
#walk_11 (continuous_11_1, 3.6 min, little glass) is held out as a test area: a whole series, never part of one.
TRAIN_LOCATIONS = ["A1_1", "A1_2", "A1_3", "A1_4", "clean_1", "clean_2", "clean_3"] + [f"walk_{n}" for n in range(1, 14) if n != 11]
#walk_14 joins validation: picking the epoch on standing rooms only stopped the GIGA runs early (epoch 8/18)
VAL_LOCATIONS = ["obstacle_room", "movement", "walk_14"]  #also picks the best epoch, so its score is a bit optimistic
TEST_LOCATIONS = ["cluttered_room", "hallway", "walk_11"]

#Model
N_PINGS_STACKED = int(os.environ.get("ECHO_N_PINGS", 4))  #input = this ping + the 3 before it (0.3 s at 10 Hz). Noise differs per ping, echoes repeat
MOTION = int(os.environ.get("ECHO_MOTION", 0))  #1: older pings moved into the newest ping's frame with odometry (echo_core motion_compensate),
#2: both, the raw stack plus the moved older pings (raw keeps the robot-fixed echoes aligned, moved the walls)
N_INPUT_CHANNELS = N_PINGS_STACKED + (N_PINGS_STACKED - 1 if MOTION == 2 else 0)  #network input images
BASE_CHANNELS = int(os.environ.get("ECHO_BASE_CHANNELS", 16))  #first-stage channels (ECHO_BASE_CHANNELS=32 sbatch ... for a 4x bigger net), doubles per stage (16-256), about 1.9 M weights
N_STAGES = 4  #each halves the image, so 64 and 512 must divide by 2^4

#Training
BATCH_SIZE = 32  #pings per weight update per GPU. torchrun on 4 GPUs: one update sees 4 x 32 pings
NUM_WORKERS = 8  #DataLoader processes per GPU on Linux, they load and augment pings (AI-LAB: 15 CPUs per GPU). Windows: 0
LEARNING_RATE = 1e-3  #start step size, falls to 0 along a cosine
WEIGHT_DECAY = 1e-4  #pulls weights towards 0 against overfitting
MAX_EPOCHS = 100  #upper limit on passes through the training data
EARLY_STOP_PATIENCE = 10  #stop after this many epochs without a higher val score_pct (val loss is a poor guide)
SEED = int(os.environ.get("ECHO_SEED", 0))  #same seed, same run
NEAR_WEIGHT = float(os.environ.get("ECHO_NEAR_WEIGHT", 1.0))  #loss weight of obstacles closer than NEAR_OBSTACLE_M (1 = as the rest)
SLANT_WEIGHT = float(os.environ.get("ECHO_SLANT_WEIGHT", 1.0))  #loss weight of walls hit at more than SLANT_DEG (mirror: no echo back)
SLANT_DEG = 30.0  #incidence angle from a line fit through the LiDAR points (make_incidence.py), 0 = square-on
NOTHING_ABOVE_DEG = float(os.environ.get("ECHO_NOTHING_ABOVE_DEG", 0))  #> 0: walls hit at more than this are labelled
#"nothing" in training, the chirp mirrors away and the net cannot hear them there (reports were arcs). 0 = off
INCIDENCE_DIR = os.path.join(DATA_DIR, "incidence")  #<session>.npy from make_incidence.py
AUGMENT_GAIN_STD = 0.5  #random constant added to the log image = gain change, image units
AUGMENT_NOISE_STD = 0.05  #random noise per pixel, image units
#Raw-audio augmentation, step 2 (2_make_dataset.py --augment K): K changed copies of each training session
AUGMENT_MIC_GAIN_STD = 0.35  #per-mic gain, log scale (about +-3 dB): the AudioMoths differ
AUGMENT_MIC_DROP_P = 0.3  #chance a ping loses one random mic (zeroed), as when mic 2 loses sync
AUGMENT_SYNC_SAMPLES = 2  #per-mic direct-chirp position jitter, +- samples (1 sample = 1.8 mm of sound)
AUGMENT_TEMPERATURE_STD_C = 2.0  #temperature error, deg C (speed of sound about +-0.35 %)

#Output and metrics
SIGMA_REJECT_M = 0.30  #directions with larger uncertainty report no return, m, at 0 m
SIGMA_REJECT_PER_M = 0.05  #plus this per metre of range: 0.30 m at 0 m, 0.50 m at 4 m
HIT_TOLERANCE_M = 0.10  #a report this close to the LiDAR counts as a hit, m, at 0 m
HIT_TOLERANCE_PER_M = 0.05  #plus this per metre of range: 10 cm at 0 m, 30 cm at 4 m
NEAR_OBSTACLE_M = 1.0  #obstacles closer than this must not be missed, m
MISS_TOO_FAR_M = 0.2  #a prediction this much too far counts as a miss, m

#ROS bag (step 1)
AUDIO_TOPIC = "/recordings"  #p7_interfaces/MicRecordings, continuous stream, one block per mic
MIC_IDS = [f"mic{k}" for k in range(N_MICS)]  #order in the message = order in echo_core MIC_POSITIONS_M
TEMPERATURE_TOPIC = "/temperature"  #sensor_msgs/Temperature
SCAN_TOPIC = "/scan"  #sensor_msgs/LaserScan
ODOM_TOPIC = "/odom"  #nav_msgs/Odometry
TF_STATIC_TOPIC = "/tf_static"  #fixed transforms between frames
ARRAY_FRAME = "mic_array"  #targets are expressed in this frame
LIDAR_FRAME = "laser"
LIDAR_POSE_IN_ARRAY = (0.004, 0.0, math.pi)  #laser in mic_array (x m, y m, yaw rad), URDF forward mode, used without /tf_static
CHIRP_DETECT_DB = 20.0  #chirp = matched-filter peak this far above the median, dB (direct chirp 23-29 dB at 10 Hz)
CHIRP_JITTER_S = 0.005  #search this far around the expected chirp time, s
PRE_CHIRP_S = 0.002  #ping window starts this long before the direct chirp, s
