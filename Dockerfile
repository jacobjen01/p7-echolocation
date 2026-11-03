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
    python3-pip \
    python3-venv \
    usbutils \
    libasound2-dev \
    alsa-utils \
    portaudio19-dev \
    x11-apps \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# RUN python3 -m venv /opt/metamoth-venv \
#     && /opt/metamoth-venv/bin/pip install --no-cache-dir metamoth

# ENV PATH="/opt/metamoth-venv/bin:$PATH"

# RUN python3 -m venv /opt/p7-venv

# RUN /opt/p7-venv/bin/pip install --no-cache-dir \
#     sounddevice \
#     metamoth \
#     pyaudio

# ENV PATH="/opt/p7-venv/bin:$PATH"

RUN pip3 install --no-cache-dir --break-system-packages \
    sounddevice \
    metamoth \
    pyaudio \
    Jetson.GPIO

RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
RUN echo "source /home/p7-echolocation/install/setup.bash" >> ~/.bashrc
RUN echo "cd /home/p7-echolocation" >> ~/.bashrc

ENV ROS_DOMAIN_ID=69
WORKDIR /home/p7-echolocation