#!/usr/bin/env bash
# run_patches_smoke.sh — verify the random polygon patch field looks right
exec > /root/patches_smoke.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_psmoke

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/psmoke_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/psmoke_field.log 2>&1 &
sleep 5

for i in 1 2 3; do
  ros2 service call /bloom/reset std_srvs/srv/Trigger {} 2>/dev/null | head -2
  sleep 1
  ros2 service call /bloom/snapshot std_srvs/srv/Trigger {} 2>/dev/null | head -2
  cp /root/bloom_snapshot.png "/mnt/d/USV具身20261013/bloom_env_out/patch_snapshot_$i.png"
done
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null
echo PATCHES_SMOKE_DONE
