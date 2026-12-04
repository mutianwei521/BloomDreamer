#!/usr/bin/env bash
# Longer settle: confirm z converges (not sinking).
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_zconv

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/z_madine3.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
for round in 1 2 3 4; do
  sleep 25
  timeout 15 gz topic -e -t /world/madine/pose/info -n 1 2>/dev/null | \
    python3 -c "
import sys, re
txt = sys.stdin.read()
m = re.search(r'name: \"wamv\"\s*id: \d+\s*position \{\s*x: ([-\d.eE+]+)\s*y: ([-\d.eE+]+)\s*z: ([-\d.eE+]+)', txt)
print('wamv z =', m.group(3) if m else 'n/a')
"
  timeout 8 gz topic -e -t /stats -n 1 2>/dev/null | grep -m1 real_time_factor
done
echo "contacts:"; timeout 10 gz topic -e -t /vrx/contacts -n 1 2>/dev/null | grep -cE "collision1|collision2"
echo "ZCONV_DONE"
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
