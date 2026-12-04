#!/usr/bin/env bash
# Movement verification: full base_link world pose before/after sustained thrust.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_PARTITION=madine_move_$RANDOM

pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null; sleep 3

ros2 launch vrx_gz competition.launch.py world:=madine headless:=true > /tmp/launch_madine5.log 2>&1 &
LPID=$!
for i in $(seq 1 40); do
  sleep 3
  if gz topic -l 2>/dev/null | grep -q "/model/wamv/pose"; then break; fi
done
sleep 15

pose_bl() {
  timeout 15 ros2 topic echo /wamv/pose --once 2>/dev/null | \
    awk '/frame_id: .*base_link/{f=1} f && /translation:/{t=1} t && /x:|y:|z:/{print; c++} c==3{exit}'
}
echo "=== base_link world pose BEFORE ==="
pose_bl
echo "=== thrust 200 (both) sustained ==="
( for k in $(seq 1 30); do
    gz topic -t /model/wamv/thrusters/left/thrust -m gz.msgs.Float64 -p 'data: 200' 2>/dev/null
    gz topic -t /model/wamv/thrusters/right/thrust -m gz.msgs.Float64 -p 'data: 200' 2>/dev/null
    sleep 2
  done ) &
TPID=$!
sleep 45
echo "=== base_link world pose AFTER (mid-thrust) ==="
pose_bl
echo "=== /clock ==="
timeout 10 ros2 topic echo /clock --once 2>/dev/null | head -3
kill $TPID 2>/dev/null
echo "=== launch log warnings ==="
grep -iE "warn|error|fail|egl|opengl|heightmap" /tmp/launch_madine5.log | head -12
echo "MOVE_TEST_DONE"
kill $LPID 2>/dev/null; sleep 2
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
