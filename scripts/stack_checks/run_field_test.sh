#!/usr/bin/env bash
# Unit test: bloom field standalone (no gazebo).
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
pkill -f bloom_field_node 2>/dev/null; sleep 1
ros2 run bloom_field bloom_field_node > /root/bloom_node.log 2>&1 &
NPID=$!
sleep 2
timeout 150 python3 /mnt/d/usv_staging/bloom_ws/src/bloom_field/test/test_field.py
RC=$?
echo TEST_RC=$RC
kill $NPID 2>/dev/null
pkill -f bloom_field_node 2>/dev/null
exit $RC
