# p7_description

Static TF (fixed transforms between frames) for the P7 payload on Spot. One `robot_state_publisher` node reads `urdf/p7_sensors.urdf.xacro` and publishes every frame once on `/tf_static`. A bag recorded with `/tf_static` therefore carries the geometry, and `machine_learning/1_convert_bags.py` finds `laser` and `mic_array` in it.

## Run

```bash
colcon build --packages-select p7_description && source install/setup.bash
ros2 launch p7_description description.launch.py              # frames only
ros2 launch p7_description description.launch.py rviz:=true   # with RViz and the CAD meshes
ros2 run tf2_ros tf2_echo mic_array laser                     # print one transform
```

Launch arguments:

| Argument | Default | Meaning |
|---|---|---|
| `parent` | `body` | Spot's body frame. Use `spot/body` if the Spot driver runs with `spot_name:=spot`. |
| `speaker_mode` | `cone` | `cone` = speaker face up under the cone. `forward` = vertical holder. |
| `box_offset_x` | `0.0` | MEASURE. Metres from Spot's frontmost rail bolt to the box's front pair of feet bolts, positive forwards. |
| `laser_height` | `0.0275` | MEASURE. Metres from the disc top to the middle of the 2D LiDAR's window. |
| `laser_yaw` | `3.1416` | `3.1416` if the LiDAR's marked front points forwards. Check it with the test below. |
| `use_mesh` | `true` | Show the meshes in RViz. |

## Frames

```
body                      Spot
└ com_box                 Com_box.step origin (box underside, CAD axes: +Y forward)
  ├ camera_link           RealSense D435i; the RealSense node adds the optical and IMU frames
  └ sensor_disc           disc centre, underside of the disc plate (same frame as the old build.py)
    ├ mic_array           speaker axis at the speaker face height, x forward (echo_core frame)
    ├ speaker             speaker face, x = direction the sound leaves the face
    ├ mic0 ... mic6       mic hole on each AudioMoth's underside, x radially outwards
    └ laser               2D LiDAR, frame_id "laser" as in config/lidar.yaml
```

## Where the numbers come from

All from the CAD unless listed under "Still to measure".

- Box on Spot: the box feet bolts are 160 mm apart, the same as Spot's T-slot rails (BD rail drawing). The feet bottoms sit on the rail top, which `spot_description` puts at body z = 0.0805 m. The frontmost rail bolt is at body x = 0.223 m.
- Disc on box: the disc's three mounting holes (radius 40 mm, at 0 and ±102.9°) only line up with the three holes in the box boss one way round. That fixes the disc centre at box (0, 120, 150) mm with disc +X pointing forwards.
- AudioMoths: board centres measured from the disc mesh at 94.5 mm radius, every 51.43°, board underside 16 mm above the plate underside. Mic hole 8 mm in from the outer edge and 34 mm down from the top edge, measured on the mic side (underside) with the USB/jack edge on the left. Seen from above, that puts the hole 16.5 mm anticlockwise of the board centre line.
- Mic numbering: mic6 at the front, then clockwise seen from above: mic0, mic1, ..., mic5.
- Speaker: the clamp cup floor sits on the speaker plate (60 mm), the speaker back rests on pads 13 mm up, and the speaker is about 10 mm thick, so the face is at 83 mm.
- RealSense: the two M3 holes on the box front (45 mm apart, Z = 70 mm) match the back of a D435/D435i. `camera_link` sits 20.75 mm in front of the back face and 17.5 mm to the camera's left of its centre (realsense2_description).

## Still to measure

1. **Box position along the rails (`box_offset_x`).** The T-slots let the box slide, so the CAD can't know it. Measure from Spot's frontmost rail bolt head to the box's front feet bolts. This only matters for navigation in Spot's frame. The ML pipeline uses `laser` relative to `mic_array`, and both sit on the disc.
2. **LiDAR scan height (`laser_height`).** Measure from the disc top surface to the middle of the LiDAR's window.
3. **LiDAR yaw (`laser_yaw`).** Put a box about 1 m straight in front of the robot. In RViz with Fixed Frame `body`, the dots must appear in front, on +x (red axis). If they appear behind, use `laser_yaw:=0.0`.

## RealSense and its IMU

Start the camera with its own TF on (the default) and the IMU enabled:

```bash
ros2 launch realsense2_camera rs_launch.py enable_gyro:=true enable_accel:=true unite_imu_method:=2
```

The camera node publishes `camera_link` → `camera_depth_optical_frame`, `camera_imu_optical_frame` and the rest. This package only publishes `com_box` → `camera_link`, so the two never publish the same frame. If you rename the camera (`camera_name:=...`), rename the `camera_link` link in the xacro to match.

## 3D LiDAR

Not placed yet. When it's mounted, copy the `laser` joint in the xacro, give it the 3D LiDAR's frame name and position, and rebuild.

## Mic positions for echo_core

`echo_core/config.py` still uses an ideal 100 mm ring rotated half a step. The real positions in `mic_array` (metres, channel order mic0..mic6, cone mode) are:

```python
MIC_POSITIONS_M = np.array([
    [+0.0793, -0.0730],  # mic0
    [-0.0076, -0.1075],  # mic1
    [-0.0888, -0.0611],  # mic2
    [-0.1031, +0.0313],  # mic3
    [-0.0398, +0.1002],  # mic4
    [+0.0535, +0.0936],  # mic5
    [+0.1065, +0.0165],  # mic6 (front)
])
```

All seven mics are 107.8 mm from the speaker axis and 67 mm below the speaker face.
