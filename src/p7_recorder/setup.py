from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'p7_recorder'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gr762',
    maintainer_email='jacobjen01@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'recorder = p7_recorder.recorder:main',
            'multi_recorder = p7_recorder.multi_recorder:main',
            'replay_recorder = p7_recorder.replay_recorder:main',
            'publishing_recorder = p7_recorder.publishing_recorder:main',
            'audio_plotter = p7_recorder.audio_plotter:main',
            'play = p7_recorder.play:main',
        ],
    },
)
