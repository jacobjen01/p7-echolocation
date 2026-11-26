from setuptools import find_packages, setup

package_name = 'p7_spot_communication'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jacob',
    maintainer_email='jacobjen01@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'test_spot = p7_spot_communication.test_spot:main',
            'spot_command_forwarder = p7_spot_communication.spot_command_forwarder:main',
            'spot_camera_publisher = p7_spot_communication.spot_camera_publisher:main',
            'spot_odometry_publisher = p7_spot_communication.spot_odometry_publisher:main',
        ],
    },
)
