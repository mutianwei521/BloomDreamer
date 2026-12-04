#!/usr/bin/env bash
# run_expert_ceiling.sh — Expert with containment measurement (gold standard)
exec > /root/expert_ceiling.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_expceil

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/ec_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/ec_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/ec_bridge.log 2>&1 &
sleep 3

# Expert with d_scale=4.0 (fair comparison with gen14e)
cd /root/dual_rssm_data
timeout 3600 ros2 run bloom_env collect_dataset \
  --episodes 10 --steps 2400 --hz 12 --expert-frac 1.0 --noise 0.0 \
  --front-finder generic --d-mode nearest --w-pen 0.3 --obs-heading \
  --circ-bonus 2.0 --u-floor 0.5 --d-scale 4.0 \
  --world madine_train \
  --out /root/dual_rssm_data/expert_ceiling.npz
echo EXPERT_CEILING_RC=$?

# Also collect with d_scale=2.5 for fair comparison with gen17d
timeout 3600 ros2 run bloom_env collect_dataset \
  --episodes 10 --steps 2400 --hz 12 --expert-frac 1.0 --noise 0.0 \
  --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading \
  --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
  --world madine_train \
  --out /root/dual_rssm_data/expert_ceiling_25.npz
echo EXPERT_CEILING_25_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo EXPERT_CEILING_DONE
