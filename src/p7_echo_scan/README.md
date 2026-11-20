# p7_echo_scan

Live echo scan: `/recordings` (p7_cpp_recorder) -> echo_core image -> U-Net (ONNX, CPU) -> `/echo_scan`
(`sensor_msgs/LaserScan`, frame `mic_array`, 64 beams of 5.625 deg from -180 deg, range `inf` = nothing or unsure,
`intensities` = sigma in m). Same front-end as the training data, one ping at a time
(`p7_echo_scan/scanner.py`). Reads `/temperature` for the speed of sound (20 deg C until it arrives).

## Run (in the container on the Jetson)

```bash
colcon build --packages-select p7_echo_scan && source install/setup.bash
ros2 launch p7_interfaces launch_everything_for_data_collection.launch.py   #mics, LiDAR, temperature, URDF
ros2 launch p7_echo_scan echo_scan.launch.py                                 #echo scan + Foxglove bridge
```

The first ~3 s (30 pings) build the per-mic templates; scans start after that. On a PC one scan takes ~70 ms;
expect ~5-7 Hz on the Orin Nano CPU. If the CPU is slower than the chirps, pings are skipped, never queued.

Model: `models/echo_unet/` (from `machine_learning/5_export.py runs/<run>`, copy `echo_unet.onnx` and
`echo_unet.json`). The node refuses a model whose image grid differs from `echo_core/config.py`.

## View from a Windows PC

Foxglove app -> Open connection -> Foxglove WebSocket -> `ws://<jetson ip>:8765`. 3D panel: add `/echo_scan` and
`/scan` (LiDAR) in another colour. Fixed frame `mic_array` shows the live scan; with odometry (an `odom` frame),
set the fixed frame to `odom` and a decay time on `/echo_scan` to build up a map.

## Test without the robot

```bash
python -m p7_echo_scan.replay_bag <bag folder> <model dir> [--session <step 1 .h5> --processed <step 2 .h5>]
```

Replays a bag's `/recordings` through the scanner (needs `pip install rosbags h5py`). With the session and
processed files of the same bag it compares with the offline pipeline. A1 standing_still_4_2: all 597 chirps found,
sync identical to offline on all mics, image correlation 0.95 (live templates come from the last 100 pings, offline
from the whole recording), 67 ms per scan on a PC.
