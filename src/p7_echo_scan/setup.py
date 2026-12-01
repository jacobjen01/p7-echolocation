from glob import glob

from setuptools import find_packages, setup

package_name = 'p7_echo_scan'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='gr762',
    maintainer_email='jacobjen01@gmail.com',
    description='Live echo scan: microphone ring audio -> echo_core image -> U-Net -> LaserScan',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'echo_scan = p7_echo_scan.echo_scan_node:main',
            'echo_map = p7_echo_scan.echo_map_node:main',
        ],
    },
)
