#Echo scan node, plus the Foxglove bridge (ws://<jetson ip>:8765) unless foxglove:=false.
#Start the sensors first (mics, temperature, URDF), e.g. launch_everything_for_data_collection.launch.py.
#  ros2 launch p7_echo_scan echo_scan.launch.py [model_dir:=...] [threads:=4] [foxglove:=false]
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('model_dir', default_value='/home/p7-echolocation/models/echo_unet'),
        DeclareLaunchArgument('threads', default_value='4'),
        DeclareLaunchArgument('foxglove', default_value='true'),
        Node(package='p7_echo_scan', executable='echo_scan', name='echo_scan', output='screen',
             parameters=[{'model_dir': LaunchConfiguration('model_dir'), 'threads': LaunchConfiguration('threads')}]),
        Node(package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge', output='screen',
             parameters=[{'port': 8765}], condition=IfCondition(LaunchConfiguration('foxglove'))),
    ])
