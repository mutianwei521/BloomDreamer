#!/usr/bin/env bash
# Isolated QoS test: publish a TFMessage manually, see if fluorometer receives.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
pkill -f fluorometer_sim 2>/dev/null; sleep 1
ros2 run bloom_field fluorometer_sim > /root/fluor_qos.log 2>&1 &
sleep 3
timeout 10 ros2 topic pub -r 2 /model/wamv/pose tf2_msgs/msg/TFMessage "{transforms: [{header: {frame_id: 'wamv/wamv'}, child_frame_id: 'wamv/wamv', transform: {translation: {x: 5.0, y: 2.0, z: 0.2}, rotation: {z: 0.0, w: 1.0}}}]}" >/dev/null 2>&1
sleep 2
echo "=== fluor log ==="; cat /root/fluor_qos.log
pkill -f fluorometer_sim 2>/dev/null
echo QOS_TEST_DONE
