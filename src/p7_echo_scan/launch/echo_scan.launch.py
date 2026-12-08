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
        #only light topics: raw audio (5 MB/s) and camera images would choke Wi-Fi. Regexes: /echo_scan.* also lets A/B scanners through
        Node(package='foxglove_bridge', executable='foxglove_bridge', name='foxglove_bridge', output='screen',
             parameters=[{'port': 8765, 'topic_whitelist': ['/echo_scan.*', '/echo_map', '/scan', '/odom', '/tf', '/tf_static', '/temperature',
                                                            '/humidity', '/joint_states', '/p7_robot_description',
                                                            '/robot_description', '/rosout']}],
             condition=IfCondition(LaunchConfiguration('foxglove'))),
    ])
