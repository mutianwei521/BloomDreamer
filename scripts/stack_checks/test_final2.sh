#!/usr/bin/env bash
# Movement + GPS verification via ROS bridges (correct topics).
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_PARTITION=madine_v2

cleanup() {
  pkill -9 -f "ros2 topic pub" 2>/dev/null
  pkill -9 -f "gz sim" 2>/dev/null
  pkill -9 -f parameter_bridge 2>/dev/null
  pkill -9 -f "ros2 launch" 2>/dev/null
}
trap cleanup EXIT

bl_pose() {
  timeout 20 ros2 topic echo /model/wamv/pose --once 2>/dev/null | \
    awk '/frame_id: .wamv\/wamv\/base_link/{f=1} f&&/translation:/{t=1} t&&/x:|y:|z:/{print $1, $2; c++} c==3{exit}'
}

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine headless:=true > /tmp/launch_v2.log 2>&1 &
for i in $(seq 1 30); do
  sleep 3
  timeout 5 ros2 topic list 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
sleep 15

echo "POSE_BEFORE:"; bl_pose
echo "GPS:"
timeout 20 ros2 topic echo /world/madine/model/wamv/link/wamv/gps_wamv_link/sensor/navsat/navsat --once 2>/dev/null | grep -E "latitude|longitude|altitude" | head -3
echo "THRUST 300 for 60s:"
timeout 60 ros2 topic pub -r 10 /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 300}' >/dev/null 2>&1 &
timeout 60 ros2 topic pub -r 10 /wamv/thrusters/right/thrust std_msgs/msg/Float64 '{data: 300}' >/dev/null 2>&1 &
sleep 62
echo "POSE_AFTER:"; bl_pose
echo "CLOCK:"; timeout 10 ros2 topic echo /clock --once 2>/dev/null | head -3
echo "V2_DONE"
