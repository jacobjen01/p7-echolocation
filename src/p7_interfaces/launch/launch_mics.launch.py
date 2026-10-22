# launch/launch_mics.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # <ws>/install/p7_interfaces/share/p7_interfaces -> <ws>
    share_dir = get_package_share_directory('p7_interfaces')
    workspace = os.path.abspath(os.path.join(share_dir, '..', '..', '..', '..'))
    default_config = os.path.join(workspace, 'config', 'mics.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config,
                              description='Path to mics yaml file'),
        Node(package='p7_cpp_recorder', executable='publishing_recorder', name='recorder',
             parameters=[LaunchConfiguration('config')], output='screen'),
    ])
