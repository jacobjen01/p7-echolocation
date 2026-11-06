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
        #(os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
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
            'service_recorder = p7_recorder.service_recorder:main',
            'publishing_recorder = p7_recorder.publishing_recorder:main',
            'temp_sensor = p7_recorder.temp_sensor:main'
        ],
    },
)
