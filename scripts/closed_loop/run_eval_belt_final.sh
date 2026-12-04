#!/usr/bin/env bash
# belt final: gen6belt_a/b (dreaming) vs gen4a_bcinit (BC-9 champion)
exec > /root/eval_belt_final.log 2>&1
set -x
source /opt/ros/jazzy/setup.bash
source /root/usv_ws/install/setup.bash
export VRX_SENSORS_ENABLED=false
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export GZ_SIM_RESOURCE_PATH=/root/usv_ws/install/vrx_gazebo/share:/root/usv_ws/install/wamv_description/share:/root/usv_ws/install/wamv_gazebo/share:/root/usv_ws/install/vrx_gz/share/vrx_gz/worlds:/root/usv_ws/install/vrx_gz/share/vrx_gz/models
export GZ_PARTITION=madine_bfinal

pkill -9 -f "gz sim" 2>/dev/null; pkill -f bloom_field_node 2>/dev/null; sleep 2
ros2 launch vrx_gz competition.launch.py world:=madine_train config_file:=/root/usv_ws/madine_spawn.yaml headless:=true > /root/bfinal_gz.log 2>&1 &
for i in $(seq 1 25); do sleep 3; timeout 5 gz topic -l 2>/dev/null | grep -q "^/model/wamv/pose$" && break; done
ros2 run bloom_field bloom_field_node --ros-args -p use_sim_time:=true > /root/bfinal_field.log 2>&1 &
sleep 4
ros2 run ros_gz_bridge parameter_bridge /world/madine_train/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V --ros-args -r /world/madine_train/dynamic_pose/info:=/bloom/wamv/pose > /root/bfinal_bridge.log 2>&1 &
sleep 3

cp "/mnt/d/USV具身20261013/bloom_env_out/server/belt_wm3.pt" /root/dual_rssm_data/server/ 2>/dev/null
rm -rf /root/dual_rssm_data/server_bfinal
mkdir -p /root/dual_rssm_data/server_bfinal
cp "/mnt/d/USV具身20261013/bloom_env_out/server/gen6belt_a.pt" \
   "/mnt/d/USV具身20261013/bloom_env_out/server/gen6belt_b.pt" \
   "/mnt/d/USV具身20261013/bloom_env_out/server/gen4a_bcinit.pt" \
   /root/dual_rssm_data/server_bfinal/
cp /mnt/d/usv_staging/bloom_ws/src/dual_rssm/fair_eval_all.py /root/dual_rssm_data/
cd /root/dual_rssm_data
timeout 7200 python3 fair_eval_all.py \
  --world-ckpt /root/dual_rssm_data/server/belt_wm3.pt \
  --v2 /root/dual_rssm_data/dreamer_online_v2.pt \
  --arms-dir /root/dual_rssm_data/server_bfinal --episodes 20 --use-ckpt-envm \
  --front-finder belt --d-mode forward --steps 200 --device cuda
echo BFINAL_RC=$?
pkill -f bloom_field_node 2>/dev/null
pkill -9 -f "gz sim" 2>/dev/null; pkill -9 -f parameter_bridge 2>/dev/null
echo BFINAL_DONE
