"""
Replay a WAV file as several microphones and run the chirp detector on it.

    ros2 launch p7_chirp_detector replay_detector.launch.py
    ros2 launch p7_chirp_detector replay_detector.launch.py wav:=recordings/pings3.wav \
        mics:=3 rate:=2.0 csv:=results/cpp_replay.csv

Paths are relative to the folder you start it from (the repo root in Docker).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    get = (lambda name: LaunchConfiguration(name).perform(context))
    mic_ids = [f'mic{i}' for i in range(int(get('mics')))]
    config = os.path.join(get_package_share_directory('p7_chirp_detector'),
                          'config', 'chirp_detector.yaml')
    return [
        Node(package='p7_recorder', executable='replay_recorder', name='replay_recorder',
             output='screen',
             parameters=[{'mic_ids': mic_ids, 'wav_files': [get('wav')],
                          'rate': float(get('rate')), 'loop': get('loop') == 'true'}]),
        Node(package='p7_chirp_detector', executable='chirp_detector', name='chirp_detector',
             output='screen', parameters=[config, {'csv_path': get('csv')}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('wav', default_value='recordings/quiet_1s.wav',
                              description='WAV file played on every simulated mic'),
        DeclareLaunchArgument('mics', default_value='7', description='number of mics'),
        DeclareLaunchArgument('rate', default_value='1.0', description='1.0 = real time'),
        DeclareLaunchArgument('loop', default_value='false'),
        DeclareLaunchArgument('csv', default_value='',
                              description='also write detections to this CSV'),
        OpaqueFunction(function=nodes),
    ])
