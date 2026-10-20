# All microphones' detections of one physical ping.
std_msgs/Header header         # stamp = earliest detection stamp of this ping
uint32 ping_id
PingDetection[] detections     # one per mic that heard it in time (a missing mic = no detection)
