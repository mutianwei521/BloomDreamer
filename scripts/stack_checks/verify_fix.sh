#!/usr/bin/env bash
# Verify: no heightmap 2^n error, no wamv mesh URI errors, boat spawns.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_fix

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine headless:=true > /root/verify_fix.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
sleep 10

echo "heightmap_errors: $(grep -c 'Heightmap final sampling' /root/verify_fix.log)"
echo "wamv_mesh_errors: $(grep -c 'Unable to find file with URI \[model://wamv' /root/verify_fix.log)"
echo "spawn_ok: $(grep -c 'Entity creation successful' /root/verify_fix.log)"
echo "scene_manager_errors: $(grep -c 'Failed to load geometry' /root/verify_fix.log)"
echo "FIX_TEST_DONE"
