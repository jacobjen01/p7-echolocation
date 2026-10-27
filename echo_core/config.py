#Front-end settings, shared by machine_learning (training) and the ROS node (robot).
#After changing the grid: new PROCESSED_VERSION in machine_learning/config.py, then train again.
#Array frame: origin at the transducer, x ahead, y left, angles + = left (ROS). 2D, LiDAR plane.
import numpy as np

#Image grid
N_DIRECTIONS = 64  #image rows
DIRECTION_MIN_DEG = -32.0  #centre of direction 0 (rightmost), deg
DIRECTION_STEP_DEG = 1.0  #deg, so -32 to +31
N_RANGE_BINS = 512  #image columns
RANGE_MIN_M = 0.15  #closer echoes are buried in the direct chirp, m
RANGE_MAX_M = 5.0  #m, bins about 9.5 mm wide

#Recording
SAMPLE_RATE_HZ = 384000  #AudioMoth setting
N_MICS = 7
PING_WINDOW_S = 0.050  #audio per ping, s (19200 samples). A 5 m echo arrives about 29 ms after the direct chirp

#Microphone array
MIC_RING_RADIUS_M = 0.10  #20 cm ring around the transducer
#Rotated half a step (25.7 deg): straight ahead falls between two mics, none sits in the beam.
#shortcut: ideal ring. Replace with measured positions once the array is built.
_MIC_ANGLES_RAD = np.radians(180 / N_MICS + 360 / N_MICS * np.arange(N_MICS))
MIC_POSITIONS_M = MIC_RING_RADIUS_M * np.stack([np.cos(_MIC_ANGLES_RAD), np.sin(_MIC_ANGLES_RAD)], axis=1)  #(7, 2) x, y
#Extra delay per mic after the direct-chirp sync, s. Covers position errors and the direct chirp
#sounding different per mic angle. Measure: aim at a flat wall, leftover wall-echo delay per mic.
MIC_DELAY_CORRECTION_S = np.zeros(N_MICS)

#Chirp
#Matched-filter template: recordings/data/quiet_1s_reference.wav samples 780-2830 (5.3 ms, 41-54 kHz).
#Recorded, not ideal, because the transducer and driver reshape the chirp.
#shortcut: one template from one mic. Replace with per-mic templates averaged over many pings.
CHIRP_TEMPLATE_FILE = "chirp_template.npy"
DIRECT_SEARCH_S = 0.010  #direct chirp must start within this time of the window start, s
