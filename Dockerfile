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
    ros-jazzy-joy \
    ros-jazzy-diagnostic-updater \
    ros-jazzy-velodyne-msgs \
    ros-jazzy-rviz2 \
    nano \
    cmake \
    ros-jazzy-rqt* \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y ros-jazzy-example-interfaces && rm -rf /var/lib/apt/lists/*