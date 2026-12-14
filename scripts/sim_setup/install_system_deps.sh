#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo: sudo bash $0" >&2; exit 1
fi

apt-get update

# 1) ArduPilot SITL prerequisites (subset for Ubuntu Jammy SITL builds)
apt-get install -y gawk libxslt1-dev libxml2-dev libtool xterm python3-wxgtk4.0 \
  python3-pexpect python3-serial python3-yaml

# 2) ardupilot_gazebo plugin (Gazebo Harmonic)
apt-get install -y rapidjson-dev libgz-sim8-dev

# 3) ROS 2 <-> Gazebo Harmonic bridge, MAVROS, and RViz
apt-get install -y ros-humble-ros-gzharmonic \
  ros-humble-mavros ros-humble-mavros-extras ros-humble-mavros-msgs \
  ros-humble-rviz2 ros-humble-tf-transformations

# 4) GeographicLib datasets required by MAVROS (geoid/magnetic/gravity)
/opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh

echo "OK: system dependencies for simulation installed."
