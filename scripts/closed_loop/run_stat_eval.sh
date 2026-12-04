#!/usr/bin/env bash
# run_stat_eval.sh — P1a: ALL methods × 10 episodes in ONE sim session
# Produces data for Table 1 + Table 2 with statistical significance
exec > /root/stat_eval.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_stateval

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/seval_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/seval_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/seval_bridge.log 2>&1 &
sleep 3

cd /root/dual_rssm_data
cp "/mnt/d/USV具身20261013/bloom_env_out/server/patches_wm12.pt" /root/dual_rssm_data/server/ 2>/dev/null

# ---- Evaluate all learned methods (10 eps each) ----
CKPT_DIR="/mnt/d/USV具身20261013/bloom_env_out/server"
METHODS="gen17d ablate_bc_only ablate_no_anchor ablate_single_head ablate_unfreeze ablate_no_bc ablate_short_dream"

for m in $METHODS; do
  echo "===== METHOD $m (10 eps) ====="
  timeout 3600 python3 log_episodes.py \
    --ckpt "$CKPT_DIR/$m.pt" \
    --world-ckpt /root/dual_rssm_data/server/patches_wm12.pt \
    --episodes 10 --steps 2400 \
    --front-finder generic --d-mode nearest \
    --w-pen 0.5 --obs-heading \
    --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
    --snap-x 300 --snap-y 170 --device cuda \
    --out /root/dual_rssm_data/stat_$m.npz
  echo "RC_$m=$?"
done

# ---- Expert baseline (10 more eps via collect_dataset) ----
echo "===== EXPERT (10 eps) ====="
timeout 3600 ros2 run bloom_env collect_dataset \
  --episodes 10 --steps 2400 --hz 12 --expert-frac 1.0 --noise 0.0 \
  --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading \
  --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
  --world madine_train \
  --out /root/dual_rssm_data/stat_expert.npz
echo "RC_expert=$?"

# ---- Random baseline (10 eps via random actions) ----
echo "===== RANDOM (10 eps) ====="
timeout 3600 ros2 run bloom_env collect_dataset \
  --episodes 10 --steps 2400 --hz 12 --expert-frac 0.0 --random-frac 1.0 \
  --front-finder generic --d-mode nearest --w-pen 0.5 --obs-heading \
  --circ-bonus 2.0 --u-floor 0.5 --d-scale 2.5 \
  --world madine_train \
  --out /root/dual_rssm_data/stat_random.npz
echo "RC_random=$?"

pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo STAT_EVAL_DONE
