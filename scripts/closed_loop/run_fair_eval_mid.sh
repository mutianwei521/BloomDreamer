#!/usr/bin/env bash
# run_fair_eval_all.sh — one sim stack, closed-loop eval of v2 + all 8 server arms
exec > /root/fair_eval_mid.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_gen2

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/gen2_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/gen2_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/gen2_bridge.log 2>&1 &
sleep 3

mkdir -p /root/dual_rssm_data/server_mid
cp "/mnt/d/USV具身20261013/bloom_env_out/server/gen4a_bcinit.pt" "/mnt/d/USV具身20261013/bloom_env_out/server/gen4a_r0.pt" "/mnt/d/USV具身20261013/bloom_env_out/server/gen4a_r2.pt" "/mnt/d/USV具身20261013/bloom_env_out/server/gen4b_r0.pt" "/mnt/d/USV具身20261013/bloom_env_out/server/gen4b_r2.pt" /root/dual_rssm_data/server_mid/
cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/fair_eval_all.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 9000 python3 fair_eval_all.py \
  --world-ckpt /root/dual_rssm_data/dual_rssm.pt \
  --v2 /root/dual_rssm_data/dreamer_online_v2.pt \
  --arms-dir /root/dual_rssm_data/server_mid --episodes 20 --use-ckpt-envm \
  --steps 200 --device cuda
echo FAIR_EVAL_ALL_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo FAIR_EVAL_ALL_DONE
