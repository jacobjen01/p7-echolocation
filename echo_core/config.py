#Front-end settings, shared by machine_learning (training) and the ROS node (robot).
#After changing the grid: new PROCESSED_VERSION in machine_learning/config.py, then train again.
#Array frame: origin at the transducer, x ahead, y left, angles + = left (ROS). 2D, LiDAR plane.
import numpy as np

#Image grid
N_DIRECTIONS = 64  #image rows
DIRECTION_MIN_DEG = -180.0  #centre of direction 0 (behind), deg
DIRECTION_STEP_DEG = 5.625  #deg, so -180 to +174.4: all round (cone mode), ahead = direction 32
FACING_DEG = 90.0  #beams use only mics within this angle; the cone housing hides the rest (test 2026-11-12: 90 best of 60/90/180)
BEAMS_PER_ROW = 6  #the beam is about 2 deg wide (7 mm waves, 21 cm ring): 6 beams 0.94 deg apart per row, strongest kept
N_RANGE_BINS = 512  #image columns
RANGE_MIN_M = 0.15  #closer echoes are buried in the direct chirp, m
RANGE_MAX_M = 5.0  #m, bins about 9.5 mm wide

#Recording
SAMPLE_RATE_HZ = 384000  #AudioMoth setting
N_MICS = 7
PING_WINDOW_S = 0.050  #audio per ping, s (19200 samples). A 5 m echo arrives about 29 ms after the direct chirp

#Microphone array
#From src/p7_description/urdf/p7_sensors.urdf.xacro, cone mode (forward mode: mic_array 4 mm further back).
#Board k at -(k+1) x 51.4 deg: mic6 ahead, then mic0-5 clockwise seen from above.
#Mic hole 106.5 mm out and 16.5 mm anticlockwise of the board centre line.
_BOARD_ANGLES_RAD = -np.radians(360 / N_MICS * (np.arange(N_MICS) + 1))
_C, _S = np.cos(_BOARD_ANGLES_RAD), np.sin(_BOARD_ANGLES_RAD)
MIC_POSITIONS_M = np.stack([0.1065 * _C - 0.0165 * _S, 0.1065 * _S + 0.0165 * _C], axis=1)  #(7, 2) x, y
#Extra delay per mic after the direct-chirp sync, s. Covers position errors and the direct chirp
#sounding different per mic angle. Measure: aim at a flat wall, leftover wall-echo delay per mic.
MIC_DELAY_CORRECTION_S = np.zeros(N_MICS)

#Chirp
#Matched-filter template: recordings/data/quiet_1s_reference.wav samples 780-2830 (5.3 ms, 41-54 kHz).
#Recorded, not ideal, because the transducer and driver reshape the chirp.
#shortcut: one template from one mic. Replace with per-mic templates averaged over many pings.
CHIRP_TEMPLATE_FILE = "chirp_template.npy"
DIRECT_SEARCH_S = 0.010  #direct chirp must start within this time of the window start, s
DIRECT_TEMPLATE_EXTRA_S = 0.001  #per-mic templates: chirp plus this much ringing after it, s
USB_PACKET_SAMPLES = 384  #a lost AudioMoth USB packet shifts that mic by this many samples (1 ms), unseen by ALSA
