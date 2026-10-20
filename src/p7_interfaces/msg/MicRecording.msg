# Audio from one microphone.
# Used by GetRecording (window around a trigger) and GetAudio (new data since a cursor).
string mic_id                     # name from mics.yaml, e.g. "mic0"
string serial                     # AudioMoth USB serial
uint32 sample_rate                # Hz
uint64 first_sample_index         # position of data[0] in this mic's stream (0 = first sample since the recorder started)
builtin_interfaces/Time stamp     # estimated capture time (ROS time) of data[0]
bool gap                          # samples are missing just before data[0] (overwritten, driver overflow or recorder restart)
uint64 newest_sample_index        # samples recorded so far = index one past the newest sample the recorder has
int16[] data
