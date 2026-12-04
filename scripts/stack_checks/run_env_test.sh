#!/usr/bin/env bash
# Full-stack verification of BloomFrontEnv: world + field + pose bridge + demo.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_env

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2

ros2 launch vrx_gz competition.launch.py world:=madine config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/env_gz.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/env_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine/dynamic_pose/info:=/bloom/wamv/pose > /root/env_pose_bridge.log 2>&1 &
sleep 3

echo "=== running demo (2 episodes x 60 steps @ 6 Hz) ==="
timeout 420 ros2 run bloom_env random_demo --episodes 2 --steps 60 --hz 6
echo "ENV_TEST_RC=$?"
echo "=== episode log tail ==="
tail -8 /root/bloom_env_out/steps.csv 2>/dev/null
echo "ENV_TEST_DONE"
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
