#!/usr/bin/env bash
exec > /root/anim_g14e.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_g14e

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/g14e_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true \
  -p layout:=patches -p current_max:=0.05 > /root/g14e_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/g14e_bridge.log 2>&1 &
sleep 3
cp "/mnt/d/USV具身20261013/bloom_env_out/server/patches_wm10.pt" /root/dual_rssm_data/server/ 2>/dev/null
cd /root/dual_rssm_data
timeout 3600 python3 log_episodes.py \
  --ckpt "/mnt/d/USV具身20261013/bloom_env_out/server/gen14e.pt" \
  --world-ckpt /root/dual_rssm_data/server/patches_wm10.pt \
  --episodes 6 --steps 2400 --front-finder generic --d-mode nearest \
  --w-pen 0.5 --obs-heading --circ-bonus 2.0 --u-floor 0.5 \
  --snap-x 300 --snap-y 170 --device cuda \
  --out /root/dual_rssm_data/anim_g14e.npz
echo LOG_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo G14E_DONE
mkdir -p /root/anim_out14e
python3 /mnt/d/usv_staging/render_topdown.py \
  --log /root/dual_rssm_data/anim_g14e.npz \
  --out-dir /root/anim_out14e --eps 0,1,2,3,4,5 --stride 8
for i in 0 1 2 3 4 5; do
  cp /root/anim_out14e/topdown_ep${i}_*.mp4 "/mnt/d/USV具身20261013/bloom_env_out/anim/gen14e_ep${i}.mp4" 2>/dev/null
done
echo RENDER_COPY_DONE
