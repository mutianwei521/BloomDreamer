#!/usr/bin/env bash
# Initialize rosdep and install vrx dependencies, then report ready for colcon.
set -e
source /opt/ros/jazzy/setup.bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  rosdep init 2>/dev/null || true
fi
rosdep update 2>&1 | tail -3
cd /root/usv_ws
rosdep install --from-paths src --ignore-src -r -y 2>&1 | tail -5
echo "ROSDEP_DONE_RC=$?"
