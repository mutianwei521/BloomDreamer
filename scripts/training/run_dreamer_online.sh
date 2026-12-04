#!/usr/bin/env bash
# Physics-Driven Dreamer v2: DreamerV3 stabilizers + prioritized replay.
exec > /root/online_v2.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_online2

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/online2_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/online2_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/online2_bridge.log 2>&1 &
sleep 3

cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/dreamer_online.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 3000 python3 dreamer_online.py --iterations 5 --episodes-per-iter 10 \
  --steps 200 --hz 12 --world madine_train --finetune-epochs 60 \
  --dream-epochs 2000 --eval-episodes 3 --replay-keep-frac 0.7 \
  --curriculum-end 0.6 --device cuda
echo ONLINE_V2_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo ONLINE_V2_DONE
