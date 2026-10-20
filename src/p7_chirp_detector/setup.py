from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'p7_chirp_detector'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'templates'), glob('templates/*.npz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gr762',
    maintainer_email='jacobjen01@gmail.com',
    description='Finds the chirp in the recordings from get_recording',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'chirp_detector = p7_chirp_detector.chirp_detector:main',
        ],
    },
)
