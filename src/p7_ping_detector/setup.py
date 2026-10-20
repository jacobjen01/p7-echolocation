from glob import glob

from setuptools import find_packages, setup

package_name = 'p7_ping_detector'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/templates',
            glob('templates/*.npz') + glob('templates/*.yaml')),
    ],
    install_requires=['setuptools', 'numpy', 'scipy', 'pyyaml', 'matplotlib'],
    zip_safe=True,
    maintainer='gr762',
    maintainer_email='jacobjen01@gmail.com',
    description='ROS-independent ping detector library and offline WAV tool',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ping_detect = p7_ping_detector.cli:main',
        ],
    },
)
