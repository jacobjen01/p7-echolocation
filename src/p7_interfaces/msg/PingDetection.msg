# One detected direct-path ping on one microphone (published by chirp_detector).
uint16 FLAG_LOW_SNR=1          # peak less than min_snr_db above the noise floor
uint16 FLAG_LOW_MATCH=2        # shape differs from the template
uint16 FLAG_CLIPPED=4          # raw samples at full scale near the ping
uint16 FLAG_LOW_PSLR=8         # something nearly as strong right after the peak
uint16 FLAG_NEAR_EDGE=16       # ping cut off at the start/end of the stream
uint16 FLAG_MISSED_BEFORE=32   # interval is about n ping periods: n-1 pings missed
uint16 FLAG_INTERVAL_SHORT=64
uint16 FLAG_INTERVAL_LONG=128
uint16 FLAG_AFTER_GAP=256      # first ping after missing audio (detector state was reset)

std_msgs/Header header         # stamp = estimated ROS time of the ping onset; frame_id = mic_id
uint32 ping_id                 # the same for all mics that heard the same ping (see PingEvent)
string mic_id
float64 sample_pos             # ping onset in this mic's stream, sub-sample (stream index from the recorder)
float32 snr_db
float32 match                  # similarity to the template, 0..1
float32 pslr_db                # peak-to-sidelobe ratio; NaN if it could not be measured
bool clipped
float32 interval_ms            # since this mic's previous ping; NaN for the first one
uint8 missed_before
uint16 quality_flags           # bitwise OR of the FLAG_* values; 0 = ok
