#!/usr/bin/env bash
# Make the WAM-V sensor suite toggleable via VRX_SENSORS_ENABLED env var,
# then rebuild vrx_gz so the change is live in the install space.
set -e
F=/root/usv_ws/src/vrx/vrx_gz/src/vrx_gz/model.py
OLD="xacro_command.append(f'vrx_sensors_enabled:=true')"
NEW="xacro_command.append(f'vrx_sensors_enabled:={os.environ.get(\"VRX_SENSORS_ENABLED\", \"true\")}')"
if grep -qF "$OLD" "$F"; then
  python3 - "$F" <<EOF
import sys
f = sys.argv[1]
s = open(f).read()
old = """xacro_command.append(f'vrx_sensors_enabled:=true')"""
new = """xacro_command.append(f'vrx_sensors_enabled:={os.environ.get("VRX_SENSORS_ENABLED", "true")}')"""
assert old in s
open(f, "w").write(s.replace(old, new))
print("patched")
EOF
else
  echo "pattern already patched or missing"
  grep -n "vrx_sensors_enabled" "$F"
fi
source /opt/ros/jazzy/setup.bash
cd /root/usv_ws
colcon build --symlink-install --packages-select vrx_gz 2>&1 | tail -3
