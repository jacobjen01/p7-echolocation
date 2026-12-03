# launch/launch_everything_for_data_collection.launch.py
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # <ws>/install/p7_interfaces/share/p7_interfaces -> <ws>
    share_dir = get_package_share_directory('p7_interfaces')
    workspace = os.path.abspath(os.path.join(share_dir, '..', '..', '..', '..'))
    launch_dir = os.path.join(share_dir, 'launch')

    # Both child launch files use a 'config' argument, so each include is
    # scoped and given its own config explicitly.
    def include(launch_file, config_arg):
        return GroupAction(scoped=True, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(launch_dir, launch_file)),
                launch_arguments={'config': LaunchConfiguration(config_arg)}.items()),
        ])

    return LaunchDescription([
        DeclareLaunchArgument('mics_config',
                              default_value=os.path.join(workspace, 'config', 'mics.yaml'),
                              description='Path to mics yaml file'),
        DeclareLaunchArgument('lidar_config',
                              default_value=os.path.join(workspace, 'config', 'lidar.yaml'),
                              description='Path to lidar yaml file'),
        DeclareLaunchArgument('enable_play',
                              default_value='true',
                              description='Whether to launch the p7_audio_helpers play node'),
        DeclareLaunchArgument('enable_spot_odom',
                              default_value='true',
                              description='Whether to publish Spot odometry (/odom + odom->body tf)'),
        DeclareLaunchArgument('enable_spot_cameras',
                              default_value='true',
                              description='Whether to publish Spot fisheye images on /spot/camera/<source>/compressed'),
        include('launch_mics.launch.py', 'mics_config'),
        include('launch_lidar.launch.py', 'lidar_config'),
        # Payload frames from the URDF, published once on /tf_static
        GroupAction(scoped=True, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('p7_description'), 'launch', 'description.launch.py'))),
        ]),
        # RealSense camera with IMU enabled; unite_imu_method 2 = linear
        # interpolation, publishing combined gyro+accel on /camera/camera/imu
        GroupAction(scoped=True, actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
                launch_arguments={
                    'enable_gyro': 'true',
                    'enable_accel': 'true',
                    'unite_imu_method': '2',
                    'enable_color': 'false',  # IMU only: the image streams cost ~2/3 of a CPU core
                    'enable_depth': 'false',  # and nothing uses them (odometry comes from Spot)
                }.items()),
        ]),

        Node(
            package='p7_recorder',
            executable='temp_sensor',
            name='temp_sensor',
            output='screen',
        ),

        Node(
            package='p7_audio_helpers',
            executable='play',
            name='player',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_play')),
        ),

        # Spot odometry via the Spot SDK: /odom and odom -> body on /tf
        Node(
            package='p7_spot_communication',
            executable='spot_odometry_publisher',
            name='spot_odometry_publisher',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_spot_odom')),
        ),

        # Spot's five body fisheye cameras as JPEGs on /spot/camera/<source>/compressed
        Node(
            package='p7_spot_communication',
            executable='spot_camera_publisher',
            name='spot_camera_publisher',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_spot_cameras')),
        ),
    ])
