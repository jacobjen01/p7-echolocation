# launch/launch_mics.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    config = os.path.join(get_package_share_directory('p7_recorder'), 'config', 'mics.yaml')
    return LaunchDescription([
        Node(package='p7_cpp_recorder', executable='publishing_recorder', name='recorder',
             parameters=[config], output='screen'),
    ])