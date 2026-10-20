from setuptools import find_packages, setup

package_name = 'p7_audio_helpers'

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
    maintainer='gr762',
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
            'audio_plotter = p7_audio_helpers.audio_plotter:main',
            'play = p7_audio_helpers.play:main',
            'live_audio_plotter = p7_audio_helpers.live_audio_plotter:main'
        ],
    },
)
