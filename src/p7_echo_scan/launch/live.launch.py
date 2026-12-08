#Everything for the live echo scan in one container: sensors (data-collection launch), echo scan + Foxglove bridge,
#Spot's odometry + cameras (spot_odometry_publisher etc. from that launch; spot:=false without Spot) and the echo occupancy map (/echo_map).
#  ros2 launch p7_echo_scan live.launch.py [spot:=false]
#Pin 33 (speaker trigger) must be an output first, after every Jetson boot: sudo busybox devmem 0x2434040 w 0x4
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(package, launch_file, arguments={}):
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory(package), 'launch', launch_file)), launch_arguments=arguments.items())


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('spot', default_value='true'),
        include('p7_interfaces', 'launch_everything_for_data_collection.launch.py',
                {'enable_spot_odom': LaunchConfiguration('spot'), 'enable_spot_cameras': LaunchConfiguration('spot')}),
        include('p7_echo_scan', 'echo_scan.launch.py'),
        #without Spot: odom = robot, so the map works standing still
        Node(package='tf2_ros', executable='static_transform_publisher', name='odom_is_body',
             arguments=['--frame-id', 'odom', '--child-frame-id', 'body'], condition=UnlessCondition(LaunchConfiguration('spot'))),
        Node(package='p7_echo_scan', executable='echo_map', name='echo_map', output='screen',  #needs odom -> mic_array
             parameters=[{'size_m': 100.0, 'resolution_m': 0.05, 'publish_period_s': 0.2,
                         'free_logodds': -0.7, 'max_logodds': 2.0}]),  #only the explored part is sent; a stale cell clears in ~0.3 s
    ])
