# launch/live_detector.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    mics = os.path.join(get_package_share_directory('p7_recorder'), 'config', 'mics.yaml')
    detector = os.path.join(get_package_share_directory('p7_chirp_detector'), 'config', 'chirp_detector.yaml')
    return LaunchDescription([
        Node(package='p7_recorder', executable='service_recorder', name='recorder',
             parameters=[mics], output='screen'),
        Node(package='p7_chirp_detector', executable='chirp_detector', name='chirp_detector',
             parameters=[detector], output='screen'),
    ])
