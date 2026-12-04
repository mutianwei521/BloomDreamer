#!/usr/bin/env bash
# Headless verification of VRX: official world first, then madine world.
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash

run_world() {
  local WORLD=$1
  echo "================ WORLD: $WORLD ================"
  ros2 launch vrx_gz competition.launch.py world:=$WORLD headless:=true > /tmp/launch_$WORLD.log 2>&1 &
  local LPID=$!
  # wait for gz server to come up
  for i in $(seq 1 40); do
    sleep 3
    if gz topic -l 2>/dev/null | grep -q "world/$WORLD"; then break; fi
    if ! kill -0 $LPID 2>/dev/null; then break; fi
  done
  echo "--- gz topics (head) ---"
  gz topic -l 2>/dev/null | head -8
  echo "--- wamv pose (1 msg) ---"
  timeout 20 gz topic -e -t /world/$WORLD/pose/info -n 1 2>/dev/null | grep -A3 "name: \"wamv\"" | head -8
  echo "--- ros topics (head) ---"
  timeout 15 ros2 topic list 2>/dev/null | head -10
  echo "--- wavefield ---"
  timeout 10 gz topic -e -t /vrx/wavefield/parameters -n 1 2>/dev/null | head -8
  kill $LPID 2>/dev/null
  pkill -f "gz sim" 2>/dev/null
  pkill -f "parameter_bridge" 2>/dev/null
  sleep 5
}

run_world sydney_regatta
run_world madine
echo "ALL_TESTS_DONE"
