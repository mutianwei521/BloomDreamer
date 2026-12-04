#!/usr/bin/env bash
# run_anim.sh — log BC-actor episodes (with field snapshots) then render MP4s
exec > /root/anim.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_anim

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/anim_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/anim_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/anim_bridge.log 2>&1 &
sleep 3

cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/log_episodes.py /root/dual_rssm_data/
mkdir -p /root/dual_rssm_data/server
cp "/mnt/d/USV具身20261013/bloom_env_out/server/gen4a_bcinit.pt" /root/dual_rssm_data/server/ 2>/dev/null
cd /root/dual_rssm_data
timeout 3600 python3 log_episodes.py \
  --ckpt /root/dual_rssm_data/server/gen4a_bcinit.pt \
  --world-ckpt /root/dual_rssm_data/dual_rssm.pt \
  --episodes 6 --steps 200 --device cuda \
  --out /root/dual_rssm_data/anim_log.npz
echo LOG_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null

python3 /mnt/d/usv_staging/render_anim.py \
  --log /root/dual_rssm_data/anim_log.npz \
  --out-dir "/mnt/d/USV具身20261013/bloom_env_out/anim"
echo RENDER_RC=$?
echo ANIM_DONE
