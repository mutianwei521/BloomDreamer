#!/usr/bin/env bash
# run_eval_v2.sh — DAgger v2 eval on PATCHES: dagger2_mix / dagger2_only /
# patch_bc_s31 (champion) — 8 episodes x 2400 steps, one session
exec > /root/eval_g12.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_evalg12

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/evalg12_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/evalg12_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/evalg12_bridge.log 2>&1 &
sleep 3

rm -rf /root/dual_rssm_data/server_evalg12
mkdir -p /root/dual_rssm_data/server_evalg12
cp "/mnt/d/USV具身20261013/bloom_env_out/server/gen12a.pt" \
   "/mnt/d/USV具身20261013/bloom_env_out/server/gen12b.pt" \
   "/mnt/d/USV具身20261013/bloom_env_out/server/gen6b.pt" \
   /root/dual_rssm_data/server_evalg12/
cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/fair_eval_all.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 7200 python3 fair_eval_all.py \
  --world-ckpt /root/dual_rssm_data/server/patches_wm8.pt \
  --v2 /root/dual_rssm_data/server_evalg12/gen12b.pt \
  --arms-dir /root/dual_rssm_data/server_evalg12 --episodes 8 --use-ckpt-envm \
  --front-finder generic --d-mode nearest --obs-heading --w-pen 1.0 --steps 2400 --device cuda
echo EVALG12_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo EVALG12_DONE
