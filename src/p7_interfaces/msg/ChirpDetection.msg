# The chirp found in one mic's recording from get_recording
std_msgs/Header header    # stamp = when get_recording was called, frame_id = mic_id
string mic_id
bool found                # false = no chirp in this recording (the numbers below are 0)
float64 onset_sample      # sample where the chirp starts. The recording starts at the trigger
float64 delay_s           # onset_sample / sample rate = time from the trigger to this mic
float32 snr_db            # how far above the noise the chirp is
float32 match             # how much it looks like the template, 0..1
