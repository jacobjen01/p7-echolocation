#All settings for steps 1-5. Step 3 copies this file into each run folder.
import os

#Image grid, defined once in echo_core/config.py so training and robot agree
from echo_core.config import (
    DIRECTION_MIN_DEG, DIRECTION_STEP_DEG, N_DIRECTIONS, N_MICS, N_RANGE_BINS,
    PING_WINDOW_S, RANGE_MAX_M, RANGE_MIN_M, SAMPLE_RATE_HZ,
)

#Paths
DATA_DIR = os.environ.get("ECHO_DATA_DIR", "/data")  #data root, /data is the Docker mount
RAW_BAG_DIR = os.path.join(DATA_DIR, "raw_bags")  #ROS 2 bags, input to step 1
SESSION_DIR = os.path.join(DATA_DIR, "sessions")  #one .h5 per recording, from step 1
PROCESSED_VERSION = "v1"  #bump when echo_core changes, keeps old data reproducible
PROCESSED_DIR = os.path.join(DATA_DIR, "processed", PROCESSED_VERSION)  #network inputs, from step 2
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")  #checkpoints, logs, exports

#Derived from the grid
NOTHING_CLASS = N_RANGE_BINS  #class 512 = nothing within range, so 513 classes per direction
RANGE_BIN_M = (RANGE_MAX_M - RANGE_MIN_M) / N_RANGE_BINS  #range bin width, m (about 9.5 mm)
N_SAMPLES_PER_PING = round(SAMPLE_RATE_HZ * PING_WINDOW_S)  #audio samples per mic per ping (19200)

#Labels
SECTOR_HALF_WIDTH_DEG = 30.0  #directions outside +-30 deg are masked, the transducer barely reaches them
TARGET_SIGMA_BINS = 2.0  #width of the soft target around the true bin, bins (about 2 cm)
MAX_PAIR_GAP_S = 0.05  #drop pings with no LiDAR scan within this time, s
ASSUMED_TEMPERATURE_C = 20.0  #used when a session has no temperature, deg C

#Split by location, never randomly: pings 0.1 s apart are near-duplicates.
#Fill in with the location names of the recordings, e.g. ["lab", "corridor"].
TRAIN_LOCATIONS = []
VAL_LOCATIONS = []
TEST_LOCATIONS = []

#Model
BASE_CHANNELS = 16  #first-stage channels, doubles per stage (16-256), about 1.9 M weights
N_STAGES = 4  #each halves the image, so 64 and 512 must divide by 2^4

#Training
BATCH_SIZE = 32  #pings per weight update
LEARNING_RATE = 1e-3  #start step size, falls to 0 along a cosine
WEIGHT_DECAY = 1e-4  #pulls weights towards 0 against overfitting
MAX_EPOCHS = 100  #upper limit on passes through the training data
EARLY_STOP_PATIENCE = 10  #stop after this many epochs without a lower val loss
SEED = 0  #same seed, same run
AUGMENT_GAIN_STD = 0.5  #random constant added to the log image = gain change, image units
AUGMENT_NOISE_STD = 0.05  #random noise per pixel, image units

#Output and metrics
SIGMA_REJECT_M = 0.30  #directions with larger uncertainty report no return, m
NEAR_OBSTACLE_M = 1.0  #obstacles closer than this must not be missed, m
MISS_TOO_FAR_M = 0.2  #a prediction this much too far counts as a miss, m

#ROS bag (step 1)
<<<<<<< HEAD
PING_TOPIC = "/echo/ping"  #EchoPing, one per chirp
=======
AUDIO_TOPIC = "/recordings"  #p7_interfaces/MicRecordings, continuous stream, one block per mic
MIC_IDS = [f"mic{k}" for k in range(N_MICS)]  #order in the message = order in echo_core MIC_POSITIONS_M
TEMPERATURE_TOPIC = "/temperature"  #sensor_msgs/Temperature
>>>>>>> 854fe103c699c3f48e062fe77b3dbf07ab76bab3
SCAN_TOPIC = "/scan"  #sensor_msgs/LaserScan
ODOM_TOPIC = "/odom"  #nav_msgs/Odometry
TF_STATIC_TOPIC = "/tf_static"  #fixed transforms between frames
ARRAY_FRAME = "mic_array"  #targets are expressed in this frame
LIDAR_FRAME = "laser"
<<<<<<< HEAD
#EchoPing definition, not final. Must match the recording node's .msg file.
ECHO_PING_MSG_DEFINITION = (
    "std_msgs/Header header  # stamp = time the chirp was emitted\n"
    "uint32 sample_rate\n"
    "uint8 n_channels\n"
    "uint32 n_samples\n"
    "float32[] mic_offsets  # seconds, one per microphone\n"
    "int16[] data  # n_channels * n_samples, channel by channel\n"
)
=======
CHIRP_DETECT_DB = 25.0  #chirp = matched-filter peak this far above the median, dB (direct chirp is 40-50 dB)
PRE_CHIRP_S = 0.002  #ping window starts this long before the direct chirp, s
>>>>>>> 854fe103c699c3f48e062fe77b3dbf07ab76bab3
