# Publishes the P7 payload frames on /tf_static (once, latched).
#   ros2 launch p7_description description.launch.py
#   ros2 launch p7_description description.launch.py parent:=spot/body rviz:=true
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

ARGS = {
    'parent': ('body', "Spot body frame ('spot/body' when the driver runs with spot_name:=spot)"),
    'speaker_mode': ('cone', "'cone' = speaker face up under the cone, 'forward' = vertical holder"),
    'box_offset_x': ('0.0', 'm, box front feet bolts ahead of Spot frontmost rail bolt (MEASURE)'),
    'laser_height': ('0.0275', 'm, 2D LiDAR scan plane above the disc top (MEASURE)'),
    'laser_yaw': ('3.141592653589793', 'rad, 3.14 = LiDAR marked front faces forward'),
    'use_mesh': ('true', 'show the CAD meshes in RViz'),
    'rviz': ('false', 'start RViz with the frames'),
}


def generate_launch_description():
    pkg = FindPackageShare('p7_description')
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'p7_sensors.urdf.xacro'])
    xacro_args = []
    for name in ARGS:
        if name != 'rviz':
            xacro_args += [' ', f'{name}:=', LaunchConfiguration(name)]
    description = ParameterValue(Command(['xacro ', xacro_file] + xacro_args), value_type=str)

    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=d, description=h) for n, (d, h) in ARGS.items()] + [
            Node(package='robot_state_publisher', executable='robot_state_publisher',
                 name='p7_state_publisher', output='screen',
                 parameters=[{'robot_description': description}],
                 # own topic name, so it never clashes with Spot's robot_description
                 remappings=[('robot_description', 'p7_robot_description')]),
            Node(package='rviz2', executable='rviz2', name='rviz2',
                 arguments=['-d', PathJoinSubstitution([pkg, 'rviz', 'p7_frames.rviz'])],
                 condition=IfCondition(LaunchConfiguration('rviz'))),
        ])
