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
    nano \
    vim \
    ros-jazzy-rqt* \
    ros-jazzy-example-interfaces \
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
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-realsense2-camera \
        ros-jazzy-realsense2-camera-msgs \
        ros-jazzy-realsense2-description \
        usbutils \
    && rm -rf /var/lib/apt/lists/*

######### IMU Realsense stuff. Remove once proper imu is installed #########################

# RealSense with IMU support (RSUSB backend, no kernel modules needed)
ARG LIBRS_VERSION=2.58.4
ARG RS_ROS_VERSION=4.58.4
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]
 
# Build tools + remove apt RealSense packages (they use the V4L2 backend, which can't see the IMU)
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential pkg-config \
        libssl-dev libusb-1.0-0-dev libudev-dev \
        python3-colcon-common-extensions python3-rosdep && \
    (apt-get remove -y "ros-${ROS_DISTRO}-librealsense2*" "ros-${ROS_DISTRO}-realsense2-*" || true) && \
    rm -rf /var/lib/apt/lists/*
 
# librealsense with the RSUSB backend (talks to the IMU over libusb)
RUN git clone --depth 1 --branch v${LIBRS_VERSION} \
        https://github.com/IntelRealSense/librealsense.git /tmp/librealsense && \
    cmake -S /tmp/librealsense -B /tmp/librealsense/build \
        -DFORCE_RSUSB_BACKEND=ON \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
        -DBUILD_TOOLS=ON && \
    cmake --build /tmp/librealsense/build -j"$(nproc)" && \
    cmake --install /tmp/librealsense/build && \
    ldconfig && \
    rm -rf /tmp/librealsense
 
# realsense-ros built from source against the librealsense above
WORKDIR /opt/rs_ws
RUN git clone --depth 1 --branch ${RS_ROS_VERSION} \
        https://github.com/IntelRealSense/realsense-ros.git src/realsense-ros && \
    source /opt/ros/${ROS_DISTRO}/setup.bash && \
    apt-get update && \
    (rosdep init || true) && rosdep update && \
    rosdep install -i --from-path src --rosdistro ${ROS_DISTRO} --skip-keys=librealsense2 -y && \
    colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release && \
    rm -rf build log /var/lib/apt/lists/*


 ##############################################################################################

RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
RUN echo "source /home/p7-echolocation/install/setup.bash" >> ~/.bashrc
RUN echo "cd /home/p7-echolocation" >> ~/.bashrc

ENV ROS_DOMAIN_ID=69
WORKDIR /home/p7-echolocation