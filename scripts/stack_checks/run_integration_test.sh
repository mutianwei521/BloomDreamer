#!/usr/bin/env bash
# Integration test: madine world (gz) + bloom field on sim time + fluorometer,
# drive the boat through the front and log the measured concentration.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_bloom

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2

ros2 launch vrx_gz competition.launch.py world:=madine config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/bloom_int_gz.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done

ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/bloom_node_int.log 2>&1 &
sleep 5
# bridge the world-level model pose (first entry = wamv world pose)
ros2 run ros_gz_bridge parameter_bridge /world/madine/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine/dynamic_pose/info:=/bloom/wamv/pose > /root/pose_bridge.log 2>&1 &
sleep 3
ros2 run bloom_field fluorometer_sim --ros-args -p use_sim_time:=true > /root/fluor_int.log 2>&1 &

echo "=== field services ==="
timeout 10 ros2 service list 2>/dev/null | grep bloom
echo "=== initial query at boat position (0,0) ==="
timeout 15 ros2 service call /bloom/query bloom_interfaces/srv/BloomQuery "{x: 0.0, y: 0.0}" 2>/dev/null

echo "=== fluorometer samples during 60s of thrust ==="
timeout 60 ros2 topic pub -r 10 /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 250}' >/dev/null 2>&1 &
timeout 60 ros2 topic pub -r 10 /wamv/thrusters/right/thrust std_msgs/msg/Float64 '{data: 250}' >/dev/null 2>&1 &
timeout 55 ros2 topic echo /bloom/fluorometer --once > /tmp/fluor_first.txt 2>/dev/null
sleep 55
timeout 15 ros2 topic echo /bloom/fluorometer --once > /tmp/fluor_last.txt 2>/dev/null
echo "first: $(cat /tmp/fluor_first.txt | head -2 | tr '\n' ' ')"
echo "last : $(cat /tmp/fluor_last.txt | head -2 | tr '\n' ' ')"

echo "=== boat pose + query after run ==="
timeout 15 gz topic -e -t /world/madine/pose/info -n 1 2>/dev/null | grep -A4 'name: "wamv"' | head -5
timeout 15 ros2 service call /bloom/query bloom_interfaces/srv/BloomQuery "{x: 0.0, y: 0.0}" 2>/dev/null
echo "=== snapshot ==="
timeout 15 ros2 service call /bloom/snapshot std_srvs/srv/Trigger 2>/dev/null | head -3
echo "INTEGRATION_DONE"
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
