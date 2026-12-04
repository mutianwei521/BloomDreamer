#!/usr/bin/env bash
# Round 2: expert demonstrations -> retrain -> re-dream -> closed-loop eval.
exec > /root/pipeline2.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_train

# --- 1) collect: 70% expert demonstrations + 15% heuristic + 15% random ---
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/pipe2_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/pipe2_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/pipe2_bridge.log 2>&1 &
sleep 3
timeout 900 ros2 run bloom_env collect_dataset --episodes 20 --steps 250 --hz 12 --world madine_train --expert-frac 0.7 --random-frac 0.15 --out /root/dual_rssm_data/dataset3.npz
echo "COLLECT_RC=$?"

# --- 2) retrain world models ---
cd /root/dual_rssm_data
timeout 600 python3 train_dual_rssm.py --data dataset3.npz --epochs 200 --seq-len 32 --batch 16 --device cuda
echo "RETRAIN_RC=$?"

# --- 3) re-dream ---
timeout 600 python3 imagine.py --data dataset3.npz --epochs 4000 --horizon 15 --device cuda
echo "DREAM_RC=$?"

# --- 4) closed-loop eval of the new actor (same sim instance still up) ---
timeout 400 python3 eval_actor.py --episodes 2 --steps 120 --hz 12 --world madine_train --device cuda
echo "EVAL_RC=$?"
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo PIPELINE2_DONE
