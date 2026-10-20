# Published by multi_recorder each time it pulses the speaker trigger (GPIO).
# For checking only: the detector finds pings by itself and does not need this.
std_msgs/Header header         # stamp = ROS time of the GPIO pulse
uint32 trigger_id
string[] mic_ids
uint64[] sample_index          # each mic's newest_sample_index at the moment of the pulse
