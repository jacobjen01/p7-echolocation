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
        ('share/' + package_name + '/templates', ['templates/template.npy']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Artem Melnyk',
    maintainer_email='artem.melnyk25@gmail.com',
    description='Package for chirp detection and signal processing',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'chirp_detector = p7_chirp_detector.chirp_detector_node:main',
            'fake_recorder = p7_chirp_detector.fake_recorder_node:main',
        ],
    },
)
