#!/usr/bin/env bash
# ROS 2 environment, then the command (default: a shell).
set -e
source /opt/ros/jazzy/setup.bash
exec "$@"
