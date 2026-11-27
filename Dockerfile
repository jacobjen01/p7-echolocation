# Use the official ROS 2 Jazzy base image
FROM ros:jazzy-ros-base

# Set noninteractive frontend
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy
SHELL ["/bin/bash", "-c"]

# Setup locales
RUN apt-get update && apt-get install -y locales \
    && locale-gen en_US en_US.UTF-8 \
    && update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 \
    && export LANG=en_US.UTF-8

#Basics
RUN apt-get update && apt-get install -y \
    git wget curl gnupg2 lsb-release \
    build-essential cmake udev sudo \
    software-properties-common \
    iproute2 iputils-ping net-tools \
    clang-format \
    pre-commit \
    python3-rosdep \
    python3-vcstool \
    python3-colcon-common-extensions \
    ros-jazzy-diagnostic-updater \
    ros-jazzy-rviz2 \
    ros-jazzy-xacro \
    ros-jazzy-robot-state-publisher \
    nano \
    vim \
    ros-jazzy-rqt* \
    ros-jazzy-example-interfaces \
    ros-jazzy-compressed-image-transport \
    python3-pip \
    python3-venv \
    usbutils \
    libasound2-dev \
    alsa-utils \
    portaudio19-dev \
    x11-apps \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*

#GPIO og audioting
RUN pip3 install --no-cache-dir --break-system-packages \
    sounddevice \
    metamoth \
    pyaudio \
    Jetson.GPIO

#Realsense
# RUN apt-get update && apt-get install -y --no-install-recommends \
#         ros-jazzy-realsense2-camera \
#         ros-jazzy-realsense2-camera-msgs \
#         ros-jazzy-realsense2-description \
#         usbutils \
#     && rm -rf /var/lib/apt/lists/*

######### IMU Realsense stuff. Remove once proper imu is installed #########################

# RealSense with IMU support (RSUSB backend, no kernel modules needed)
RUN apt-get update && apt-get install -y git cmake build-essential pkg-config \
    libusb-1.0-0-dev libssl-dev libudev-dev; \
    apt-get remove -y "ros-${ROS_DISTRO}-*realsense2*" || true

RUN git clone --depth 1 -b v2.58.4 https://github.com/IntelRealSense/librealsense /tmp/lrs \
    && cmake -S /tmp/lrs -B /tmp/lrs/build -DFORCE_RSUSB_BACKEND=ON -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
    && cmake --build /tmp/lrs/build -j$(nproc) && cmake --install /tmp/lrs/build \
    && ldconfig && rm -rf /tmp/lrs

RUN git clone --depth 1 -b 4.58.4 https://github.com/IntelRealSense/realsense-ros /opt/rs_ws/src/realsense-ros \
    && cd /opt/rs_ws && . /opt/ros/$ROS_DISTRO/setup.sh \
    && rosdep update && rosdep install -iy --from-path src --skip-keys=librealsense2 \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release


##############################################################################################

# Spot communication
RUN python3 -m pip install --no-cache-dir --upgrade --break-system-packages \
    bosdyn-client \
    bosdyn-mission \
    bosdyn-choreography-client \
    bosdyn-orbit

# Temp sensor & stuff
RUN apt-get update && apt-get install -y \
    i2c-tools \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages smbus2

# SLAM Gmapping
# RUN apt-get update && apt-get install -y --no-install-recommends \
#         libncurses-dev \
#         ros-jazzy-tf2-geometry-msgs \
#         ros-jazzy-laser-geometry \
#         ros-jazzy-nav2-map-server \
#     && git clone https://github.com/zacSuo/ros2_gmapping.git /opt/slam_ws/src/gmapping \
#     && cd /opt/slam_ws && source /opt/ros/jazzy/setup.bash \
#     && rosdep update \
#     && rosdep install --from-paths src --ignore-src -y --skip-keys="ncurses" \
#     && colcon build --packages-select openslam_gmapping slam_gmapping \
#         --cmake-args -DCMAKE_BUILD_TYPE=Release \
#     && rm -rf /var/lib/apt/lists/*


RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-slam-toolbox \
        ros-jazzy-robot-localization \
        ros-jazzy-pointcloud-to-laserscan \
        ros-jazzy-nav2-map-server \
    && rm -rf /var/lib/apt/lists/*

# Echo scan (src/p7_echo_scan): network on the GPU (CPU fallback), live view in Foxglove (ws://<jetson ip>:8765)
RUN apt-get update && apt-get install -y ros-jazzy-foxglove-bridge \
    && rm -rf /var/lib/apt/lists/*
# GPU build for JetPack 7 (CUDA 13, SBSA layout); CUDA and cuDNN come from the host, see docker-compose.yml
RUN if [ "$(uname -m)" = "aarch64" ]; then \
        pip3 install --no-cache-dir --break-system-packages \
            --extra-index-url https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple \
            onnxruntime-gpu==1.24.0; \
    else \
        pip3 install --no-cache-dir --break-system-packages onnxruntime; \
    fi
# echo_core (the signal-processing front-end) straight from the mounted repo, so edits need no rebuild
ENV PYTHONPATH=/home/p7-echolocation



RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
RUN echo "source /home/p7-echolocation/install/setup.bash" >> ~/.bashrc
RUN echo "cd /home/p7-echolocation" >> ~/.bashrc
RUN echo "source /opt/rs_ws/install/setup.bash" >> ~/.bashrc
RUN echo "source /opt/slam_ws/install/setup.bash" >> ~/.bashrc

ENV ROS_DOMAIN_ID=69
WORKDIR /home/p7-echolocation
