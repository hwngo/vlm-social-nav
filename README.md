# VLM + RL Social Navigation (`vlm_rl_group`)

## 1. Clone & Build Workspace
```bash
git clone https://github.com/hwngo/vlm-social-nav.git ~/vlm_rl_group
cd ~/vlm_rl_group
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to social_rl social_navigation
source install/setup.bash
```

## 2. Tải Model (Hugging Face)
```bash
cd ~/vlm_rl_group
hf download hwngo/vlmrl-v1-4bit --local-dir vlmrl-v1-4bit-91.43%-nb
hf download hwngo/vlmdwa-v1-4bit --local-dir vlmdwa-v1-4bit-70.84%
hf download hwngo/yolo26n-pose-openvino --local-dir yolo26n-pose_openvino_model
```
*(Chưa có Policy RL).*

## 3. Quy trình Git nhóm (Cấm push thẳng `main`)
```bash
# Tạo nhánh cá nhân (làm 1 lần đầu)
git checkout -b feat/ten-ban

# Lưu & đẩy code lên nhánh riêng
git add . && git commit -m "mo ta thay doi" && git push -u origin feat/ten-ban

# Cập nhật code mới nhất từ main về nhánh mình
git fetch origin && git merge origin/main
```

## 4. Chạy Mô phỏng (Gazebo)
Mở 4 terminal (đã `source /opt/ros/humble/setup.bash && source ~/vlm_rl_group/install/setup.bash`):
```bash
# Gazebo
ros2 launch linorobot2_gazebo gazebo.launch.py gui:=false run_ekf:=true

# Perception + VLM
ros2 launch social_navigation social_bringup.launch.py sim:=true vlm_interaction:=true yolo_model_path:=$HOME/vlm_rl_group/yolo26n-pose_openvino_model

# Spawn người (talking / waiting / walking)
ros2 launch social_navigation social_sim.launch.py scenario:=talking

# RL Agent + RViz (gửi goal tới /rl_goal_pose)
ros2 launch social_rl rl_agent.launch.py model_path:=$HOME/vlm_rl_group/final_model.zip sim:=true localization:=true rviz:=true people:=perception
```
## 5. Train RL
```bash
ros2 launch social_rl rl_train.launch.py
```

## 6. Chạy Robot thật
```bash
# micro-ros
LINOROBOT2_LASER_SENSOR="" LINOROBOT2_DEPTH_SENSOR="" ros2 launch linorobot2_bringup bringup.launch.py base_serial_port:=/dev/ttyUSB1

# lidar
ros2 launch ldlidar_stl_ros2 ld19.launch.py port_name:=/dev/ttyUSB0

# depth camera
ros2 launch realsense2_camera rs_launch.py camera_name:=camera camera_namespace:=/ align_depth.enable:=true enable_sync:=true rgb_camera.color_profile:=424x240x15 depth_module.depth_profile:=480x270x15 

# stream camera
ifconfig
ros2 launch social_camera_zmq zmq_camera_sender.launch.py \
  config_file:=$(ros2 pkg prefix social_camera_zmq)/share/social_camera_zmq/config/pi_realsense_d435i.yaml

# receiver camera
PI_IP=192.168.1.10
ros2 run social_camera_zmq zmq_camera_receiver.py --ros-args \
  --params-file "$(ros2 pkg prefix social_camera_zmq)/share/social_camera_zmq/config/laptop_rgbd.yaml"

# YOLO
ros2 run social_perception social_vlm_perception.py --ros-args \
  --params-file "$(ros2 pkg prefix social_perception)/share/social_perception/config/social_vlm_perception_real.yaml" \
  -p target_frame:=odom \
  -p yolo_model_path:=/home/hung/vlm_rl_group/yolo26n-pose_openvino_model \
  --remap /camera/depth/image_raw:=/camera/aligned_depth_to_color/image_raw \
  --remap /camera/depth/camera_info:=/camera/aligned_depth_to_color/camera_info

# VLM
ros2 run social_perception social_vlm_interaction.py --ros-args \
  --params-file "$(ros2 pkg prefix social_perception)/share/social_perception/config/social_vlm_interaction_real.yaml" \
  -p mock_vlm:=false 

ros2 run social_perception social_vlm_interaction.py --ros-args \
  --params-file "$(ros2 pkg prefix social_perception)/share/social_perception/config/vlm_dwa_vlm.yaml" \
  -p enable_vlm:=true \
  -p mock_vlm:=false

# RL
ros2 launch social_rl rl_agent.launch.py \
  model_path:=/home/hung/social_rl_runs/son/final_model.zip \
  sim:=false localization:=true people:=perception rviz:=true mock_fixed_waiting:=false

# DWB
ros2 launch linorobot2_navigation vlm_dwa_baseline.launch.py \
  map:=/home/hung/vlm_rl_group/linorobot2_navigation/maps/map_real_vlm_rl.yaml \
  rviz:=true
```