# Audio and matched-filter envelope right after one ping on one microphone.
# Index i of raw and envelope = a delay of i / sample_rate after the direct path
# (plus window_start_ms): an echo arriving t seconds after the direct path is at i = t * sample_rate.
std_msgs/Header header         # same stamp as the matching PingDetection
uint32 ping_id
string mic_id
uint32 sample_rate
float32 window_start_ms        # usually 0 = the direct path
float32 noise_floor            # envelope noise floor: envelope / noise_floor = SNR (linear)
int16[] raw                    # raw samples from the ping onset (empty if publishing raw is disabled)
float32[] envelope             # matched-filter envelope from the direct-path peak (empty if disabled)
