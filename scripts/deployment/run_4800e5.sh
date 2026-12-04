#!/usr/bin/env bash
exec > /root/run4800e5.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_4800e5
pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/r48e5_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true -p layout:=patches -p current_max:=0.05 > /root/r48e5_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/r48e5_bridge.log 2>&1 &
sleep 3
cd /root/dual_rssm_data
timeout 14400 python3 /root/dual_rssm_data/eval_hier_ens2.py \
  --ckpt "/mnt/d/USV具身20261013/bloom_env_out/server/champB.pt" \
         "/mnt/d/USV具身20261013/bloom_env_out/server/champJ.pt" \
         "/mnt/d/USV具身20261013/bloom_env_out/server/champM.pt" \
         "/mnt/d/USV具身20261013/bloom_env_out/server/champN.pt" \
         "/mnt/d/USV具身20261013/bloom_env_out/server/champL.pt" \
  --world-ckpt /root/dual_rssm_data/server/patches_wm12.pt \
  --episodes 20 --steps 4800 --wrap-steps 800 --device cuda \
  --out /root/dual_rssm_data/stat_4800_ens5.npz
echo RC4800E5=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo RUN4800E5_DONE
