#!/usr/bin/env bash
# Step-5 data collection on the fast training world (RTF cap released).
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_train

WORLD=madine_train
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2

ros2 launch vrx_gz competition.launch.py world:=$WORLD config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/collect_gz.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/collect_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/$WORLD/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/$WORLD/dynamic_pose/info:=/bloom/wamv/pose > /root/collect_bridge.log 2>&1 &
sleep 3

echo "=== RTF check (10 s) ==="
sleep 10
timeout 8 gz topic -e -t /world/$WORLD/stats -n 1 2>/dev/null | grep -m1 real_time_factor

echo "=== collecting 15 episodes x 250 steps @ 12 Hz ==="
timeout 1500 ros2 run bloom_env collect_dataset --episodes 15 --steps 250 --hz 12 --world $WORLD --out /root/dual_rssm_data/dataset.npz
echo "COLLECT_RC=$?"
ls -la /root/dual_rssm_data/ 2>/dev/null
echo COLLECT_DONE
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
