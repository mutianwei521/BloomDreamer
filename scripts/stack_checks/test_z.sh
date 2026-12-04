#!/usr/bin/env bash
# Control experiment: wamv float height in sydney (official) vs madine (ours),
# plus contact check in madine.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models

get_z() {
  local WORLD=$1
  timeout 15 gz topic -e -t /world/$WORLD/pose/info -n 1 2>/dev/null | \
    python3 -c "
import sys, re
txt = sys.stdin.read()
m = re.search(r'name: \"wamv\"\s*id: \d+\s*position \{\s*x: ([-\d.eE+]+)\s*y: ([-\d.eE+]+)\s*z: ([-\d.eE+]+)', txt)
print('wamv z =', m.group(3) if m else 'n/a')
"
}

run_and_settle() {
  local WORLD=$1
  export GZ_PARTITION=ztest_$WORLD
  pkill -9 -f "gz sim" 2>/dev/null; sleep 2
  ros2 launch vrx_gz competition.launch.py world:=$WORLD config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/z_$WORLD.log 2>&1 &
  for i in $(seq 1 25); do
    sleep 3
    timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
  done
  sleep 40
  echo "=== $WORLD ==="
  get_z $WORLD
  timeout 10 gz topic -e -t /vrx/contacts -n 1 2>/dev/null | grep -cE "collision1|collision2" | sed 's/^/contact entries: /'
  pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
  sleep 3
}

run_and_settle sydney_regatta
run_and_settle madine
echo CONTROL_DONE
