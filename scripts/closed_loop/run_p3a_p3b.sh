#!/usr/bin/env bash
# run_p3a_p3b.sh — Disturbance robustness + patch scaling (parallel)
exec > /root/p3_experiments.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models

start_stack() {
  local CUR=$1 PMAX=$2 PART=$3
  pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
  export GZ_PARTITION=$PART
  ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/p3_${PART}_gz.log 2>&1 &
  for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
  ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
    -p layout:=patches -p current_max:=$CUR -p patch_max:=$PMAX > /root/p3_${PART}_field.log 2>&1 &
  sleep 4
  ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/p3_${PART}_bridge.log 2>&1 &
  sleep 3
}

stop_stack() {
  pkill -f bloom_field_node 2>/dev/null
  pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null; sleep 2
}

cd /root/dual_rssm_data
CKPT="/mnt/d/USV具身20261013/bloom_env_out/server/gen17d.pt"
WM="/root/dual_rssm_data/server/patches_wm12.pt"
COMMON="--ckpt $CKPT --world-ckpt $WM --episodes 4 --steps 2400 --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 --snap-x 300 --snap-y 170 --device cuda"

# ---- P3a: Disturbance robustness (current gradient) ----
echo "===== P3a: DISTURBANCE ROBUSTNESS ====="
for CUR in 0.05 0.08 0.10 0.15; do
  echo "--- current_max=$CUR ---"
  start_stack $CUR 6 "p3a_$CUR"
  timeout 1200 python3 log_episodes.py $COMMON \
    --out /root/dual_rssm_data/p3a_cur${CUR}.npz
  echo "RC_cur$CUR=$?"
  stop_stack
done

# ---- P3b: Patch scaling ----
echo "===== P3b: PATCH SCALING ====="
for PMAX in 6 10 15; do
  echo "--- patch_max=$PMAX ---"
  start_stack 0.05 $PMAX "p3b_$PMAX"
  timeout 1200 python3 log_episodes.py $COMMON \
    --out /root/dual_rssm_data/p3b_pmax${PMAX}.npz
  echo "RC_pmax$PMAX=$?"
  stop_stack
done

echo P3_EXPERIMENTS_DONE
