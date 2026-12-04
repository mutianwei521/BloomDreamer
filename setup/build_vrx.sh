#!/usr/bin/env bash
# rosdep + colcon build of the VRX workspace.
set -e
source /opt/ros/jazzy/setup.bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  rosdep init || true
fi
rosdep update 2>&1 | tail -2
cd /root/usv_ws
rosdep install --from-paths src --ignore-src -r -y 2>&1 | tail -4
echo "=== building ==="
colcon build --symlink-install --event-handlers console_direct- 2>&1 | tail -15
echo "COLCON_DONE_RC=$?"
ls install/ 2>/dev/null
