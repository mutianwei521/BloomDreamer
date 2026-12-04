#!/usr/bin/env bash
# Verify wamv world pose at origin via world-level pose publisher.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_spawn2

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/spawn_test2.log 2>&1 &

for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "/world/madine/pose/info" && break
done
echo "pose topic present: $(gz topic -l 2>/dev/null | grep -c pose/info)"
timeout 20 gz topic -e -t /world/madine/pose/info -n 3 > /root/worldpose.txt 2>&1
python3 - <<'EOF'
import re
txt = open('/root/worldpose.txt', errors='ignore').read()
m = re.findall(r'name: "wamv"\s*(?:id: \d+\s*)?pose \{\s*position \{\s*x: ([-\d.eE+]+)\s*y: ([-\d.eE+]+)\s*z: ([-\d.eE+]+)', txt)
print("wamv world pose samples:", m[:3] if m else "not captured")
print("names seen:", sorted(set(re.findall(r'name: "([^"]+)"', txt)))[:8])
EOF
echo "SPAWN2_DONE"
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
