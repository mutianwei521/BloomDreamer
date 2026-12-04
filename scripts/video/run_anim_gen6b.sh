#!/usr/bin/env bash
# gen6b champion closure animation
exec > /root/anim_g6b.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_g6b

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/g6b_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/g6b_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/g6b_bridge.log 2>&1 &
sleep 3

cp "/mnt/d/USV具身20261013/bloom_env_out/server/patches_wm3.pt" /root/dual_rssm_data/server/ 2>/dev/null
cd /root/dual_rssm_data
timeout 3600 python3 log_episodes.py \
  --ckpt "/mnt/d/USV具身20261013/bloom_env_out/server/gen6b.pt" \
  --world-ckpt /root/dual_rssm_data/server/patches_wm3.pt \
  --episodes 4 --steps 2400 --front-finder generic --d-mode nearest \
  --snap-x 300 --snap-y 170 --device cuda \
  --out /root/dual_rssm_data/anim_g6b.npz
echo LOG_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null

python3 /mnt/d/usv_staging/render_topdown.py \
  --log /root/dual_rssm_data/anim_g6b.npz \
  --out-dir "/mnt/d/USV具身20261013/bloom_env_out/anim" \
  --eps 0,1,2,3 --stride 8
echo RENDER_RC=$?
echo G6B_ANIM_DONE
