#!/usr/bin/env bash
# Probe: what frames does the Pose_V->TFMessage bridge actually produce,
# for /model/wamv/pose and /world/madine/dynamic_pose/info?
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_probe

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/probe_gz.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
sleep 8
ros2 run ros_gz_bridge parameter_bridge /world/madine/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V > /root/probe_bridge.log 2>&1 &
sleep 6
timeout 20 ros2 topic pub -r 10 /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 200}' >/dev/null 2>&1 &
timeout 20 ros2 topic pub -r 10 /wamv/thrusters/right/thrust std_msgs/msg/Float64 '{data: 200}' >/dev/null 2>&1 &

echo "=== /model/wamv/pose frames (first msg, all children) ==="
timeout 15 ros2 topic echo /model/wamv/pose --once 2>/dev/null | grep -E "frame_id|child_frame_id|x:|y:" | head -24
echo "=== /world/madine/dynamic_pose/info frames ==="
timeout 15 ros2 topic echo /world/madine/dynamic_pose/info --once 2>/dev/null | grep -E "frame_id|child_frame_id" | head -12
echo "=== gz truth wamv pose ==="
timeout 15 gz topic -e -t /world/madine/pose/info -n 1 2>/dev/null | grep -A4 'name: "wamv"' | head -5
echo PROBE_DONE
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
