#!/usr/bin/env bash
# Screen realistic-field arms on realistic gradient field (bg 0.12)
exec > /root/real_screen.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_real
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/rs_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 -p bg_level:=0.12 > /root/rs_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/rs_bridge.log 2>&1 &
sleep 3
cd /root/dual_rssm_data
CKPT_DIR="/mnt/d/USV具身20261013/bloom_env_out/server"
for m in $ARMS; do
  echo "===== REAL $m (10 eps) ====="
  timeout 3600 python3 log_episodes.py \
    --ckpt "$CKPT_DIR/$m.pt" \
    --world-ckpt /root/dual_rssm_data/server/wm14.pt \
    --episodes 10 --steps 2400 \
    --front-finder generic --d-mode nearest \
    --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
    --snap-x 300 --snap-y 170 --device cuda \
    --out /root/dual_rssm_data/real_$m.npz
  echo "RC_real_$m=$?"
done
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo REAL_SCREEN_DONE
