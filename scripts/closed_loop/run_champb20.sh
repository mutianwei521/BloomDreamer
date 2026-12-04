#!/usr/bin/env bash
# FINAL champion verification: champB raw actor, 20 episodes
exec > /root/champb20.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_cb20
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/cb_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/cb_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/cb_bridge.log 2>&1 &
sleep 3
cd /root/dual_rssm_data
CKPT_DIR="/mnt/d/USV具身20261013/bloom_env_out/server"
timeout 7200 python3 log_episodes.py \
  --ckpt "$CKPT_DIR/champB.pt" \
  --world-ckpt /root/dual_rssm_data/server/patches_wm12.pt \
  --episodes 20 --steps 2400 \
  --front-finder generic --d-mode nearest \
  --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
  --snap-x 300 --snap-y 170 --device cuda \
  --out /root/dual_rssm_data/stat20_champB.npz
echo "RC_champb20=$?"
timeout 7200 python3 /root/dual_rssm_data/log_expert_snap.py --episodes 20 --steps 2400 \
  --out /root/dual_rssm_data/stat20_expert.npz
echo "RC_expert20=$?"
timeout 7200 python3 log_episodes.py \
  --ckpt "$CKPT_DIR/gen17d.pt" \
  --world-ckpt /root/dual_rssm_data/server/patches_wm12.pt \
  --episodes 20 --steps 2400 \
  --front-finder generic --d-mode nearest \
  --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
  --snap-x 300 --snap-y 170 --device cuda \
  --out /root/dual_rssm_data/stat20_gen17d.npz
echo "RC_gen17d20=$?"
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo FINAL20_DONE
