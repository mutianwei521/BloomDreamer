#!/usr/bin/env bash
# FINAL clean verification, hard-capped at 280s, trap-based cleanup.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_PARTITION=madine_final

cleanup() {
  pkill -9 -f "gz sim" 2>/dev/null
  pkill -9 -f parameter_bridge 2>/dev/null
  pkill -9 -f "ros2 launch" 2>/dev/null
}
trap cleanup EXIT

wamv_pose() {
  timeout 20 gz topic -e -t /world/madine/pose/info -n 1 2>/dev/null | \
    awk '/^name: "wamv"$/{f=1} f&&/position:/{p=1} p&&/x:|y:|z:/{print $1, $2; c++} c==3{exit}'
}

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine headless:=true > /tmp/launch_final.log 2>&1 &
for i in $(seq 1 30); do
  sleep 3
  gz topic -l 2>/dev/null | grep -q "/model/wamv/pose" && break
done
sleep 20

echo "POSE_BEFORE:"; wamv_pose
echo "THRUST_START"
( end=$((SECONDS+70)); while [ $SECONDS -lt $end ]; do
    gz topic -t /model/wamv/thrusters/left/thrust -m gz.msgs.Float64 -p 'data: 300' 2>/dev/null
    gz topic -t /model/wamv/thrusters/right/thrust -m gz.msgs.Float64 -p 'data: 300' 2>/dev/null
    sleep 2
  done ) &
TPID=$!
sleep 75
echo "POSE_AFTER:"; wamv_pose
echo "CLOCK:"; timeout 10 gz topic -e -t /stats -n 1 2>/dev/null | grep -E "iterations|real_time_factor"
kill $TPID 2>/dev/null
echo "LOG_TAIL:"; grep -iE "error|warn" /tmp/launch_final.log | tail -6
echo "FINAL_DONE"
