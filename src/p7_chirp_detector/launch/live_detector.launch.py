"""
Real microphones: multi_recorder (AudioMoths + ping trigger) and the chirp detector.

    ros2 launch p7_chirp_detector live_detector.launch.py
    ros2 launch p7_chirp_detector live_detector.launch.py csv:=results/live.csv

Mics, serials and the ping period are set in p7_recorder/config/mics.yaml.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    mics = os.path.join(get_package_share_directory('p7_recorder'), 'config', 'mics.yaml')
    detector = os.path.join(get_package_share_directory('p7_chirp_detector'),
                            'config', 'chirp_detector.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('csv', default_value='',
                              description='also write detections to this CSV'),
        Node(package='p7_recorder', executable='multi_recorder', name='multi_recorder',
             output='screen', parameters=[mics]),
        Node(package='p7_chirp_detector', executable='chirp_detector', name='chirp_detector',
             output='screen',
             parameters=[detector, {'csv_path': LaunchConfiguration('csv')}]),
    ])
