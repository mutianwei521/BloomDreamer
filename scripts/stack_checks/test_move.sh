#!/usr/bin/env bash
# Movement verification: capture the pose STREAM during thrust, compare first/last.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export GZ_PARTITION=madine_mv5

first_last() {
  python3 - "$1" <<'EOF'
import re, sys
txt = open(sys.argv[1], errors="ignore").read()
pos = re.findall(r'position \{\s*x: ([-\d.e+]+)\s*y: ([-\d.e+]+)\s*z: ([-\d.e+]+)', txt)
if not pos:
    print("NO_POSE_MESSAGES (boat static, topic publishes on change only)")
else:
    f, l = pos[0], pos[-1]
    print(f"first: x={f[0]} y={f[1]} z={f[2]}")
    print(f"last : x={l[0]} y={l[1]} z={l[2]}  ({len(pos)} pose entries)")
EOF
}

pkill -9 -f "gz sim" 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine headless:=true > /root/launch_mv5.log 2>&1 &
for i in $(seq 1 25); do
  sleep 3
  timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break
done
sleep 15

rm -f /root/pose_stream.txt
timeout 55 gz topic -e -t /model/wamv/pose > /root/pose_stream.txt 2>&1 &
sleep 5
timeout 40 ros2 topic pub -r 10 /wamv/thrusters/left/thrust std_msgs/msg/Float64 '{data: 300}' >/dev/null 2>&1 &
timeout 40 ros2 topic pub -r 10 /wamv/thrusters/right/thrust std_msgs/msg/Float64 '{data: 300}' >/dev/null 2>&1 &
sleep 50

echo "POSE_STREAM_RESULT:"; first_last /root/pose_stream.txt
echo "THRUST_DELIVERED:"
grep -c "Passing message" /root/launch_mv5.log 2>/dev/null || echo 0
echo "CLOCK:"; timeout 8 ros2 topic echo /clock --once 2>/dev/null | head -3
echo "MV5_DONE"
