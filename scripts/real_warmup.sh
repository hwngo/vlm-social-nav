#!/usr/bin/env bash
# Start the real robot's sensor and TF stack without publishing motion commands.
# All checks use ROS_DOMAIN_ID=0 and real time; each component has its own log.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="$(cd -- "$script_dir/.." && pwd)"
base_port="/dev/ttyUSB1"
lidar_port="/dev/ttyUSB0"
agent_image="microros/micro-ros-agent:jazzy"
dry_run=false

usage() {
    cat <<'EOF'
Usage: scripts/real_warmup.sh [--base-port DEVICE] [--lidar-port DEVICE] [--dry-run]

Starts one micro-ROS Agent, LD19, D435i, robot description and EKF.
Use Ctrl+C to stop only the processes started by this script.
Set LINOROBOT2_BASE before starting if the robot is not the default 2wd.
No node in this script publishes /cmd_vel.
EOF
}

while (($#)); do
    case "$1" in
        --base-port|--lidar-port)
            if (($# < 2)); then
                printf '[FAIL:ARGS] %s needs a device path\n' "$1" >&2
                exit 2
            fi
            if [[ "$1" == --base-port ]]; then base_port="$2"; else lidar_port="$2"; fi
            shift 2
            ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf '[FAIL:ARGS] Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

robot_base="${LINOROBOT2_BASE:-2wd}"
agent_name="vlm-real-warmup-${USER:-user}-$$"

declare -A pids=()
declare -A logs=()
started=()
stopping=false
log_dir=""

show_log() {
    local key="$1"
    if [[ -n "${logs[$key]:-}" && -f "${logs[$key]}" ]]; then
        printf '\n--- %s: %s (last 35 lines) ---\n' "$key" "${logs[$key]}" >&2
        tail -n 35 "${logs[$key]}" >&2
    fi
}

fail() {
    local stage="$1" message="$2" owner="${3:-}"
    printf '\n[FAIL:%s] %s\n' "$stage" "$message" >&2
    [[ -z "$owner" ]] || show_log "$owner"
    [[ -z "$log_dir" ]] || printf 'All logs: %s\n' "$log_dir" >&2
    exit 1
}

cleanup() {
    local key pid i
    [[ "$stopping" == false ]] || return
    stopping=true
    ((${#started[@]})) || return
    printf '\nStopping warm up components...\n'
    # Stop this exact Docker container; never stop another user's agent.
    if [[ -n "${pids[AGENT]:-}" ]]; then
        docker stop --time 2 "$agent_name" >/dev/null 2>&1 || true
    fi
    for ((i=${#started[@]}-1; i>=0; i--)); do
        key="${started[i]}"
        pid="${pids[$key]}"
        kill -INT -- "-$pid" 2>/dev/null || true
    done
    sleep 1
    for ((i=${#started[@]}-1; i>=0; i--)); do
        key="${started[i]}"
        pid="${pids[$key]}"
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM -- "-$pid" 2>/dev/null || true
        fi
    done
    printf 'Warm up stopped. Logs: %s\n' "$log_dir"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

agent_cmd=(docker run --rm --name "$agent_name" --network host --ipc host
    "--device=$base_port:$base_port" -e ROS_DOMAIN_ID=0 -e ROS_LOCALHOST_ONLY=0
    "$agent_image" serial --dev "$base_port" --baudrate 115200 -v 6)
lidar_cmd=(ros2 launch linorobot2_bringup lasers.launch.py
    sensor:=ld19 "lidar_serial_port:=$lidar_port")
camera_cmd=(ros2 launch realsense2_camera rs_launch.py
    align_depth.enable:=true enable_sync:=true enable_color:=true enable_depth:=true
    rgb_camera.color_profile:=424x240x15
    depth_module.depth_profile:=480x270x15)
description_cmd=(ros2 launch linorobot2_description description.launch.py rviz:=false)
ekf_cmd=(ros2 run robot_localization ekf_node --ros-args
    --params-file "$workspace_dir/linorobot2_base/config/ekf.yaml"
    -r odometry/filtered:=/odom)

if [[ "$dry_run" == true ]]; then
    printf 'Workspace: %s\nRobot URDF: %s\nROS_DOMAIN_ID: 0\n' "$workspace_dir" "$robot_base"
    for key in agent_cmd lidar_cmd camera_cmd description_cmd ekf_cmd; do
        declare -n command_ref="$key"
        printf '%s: ' "$key"
        printf '%q ' "${command_ref[@]}"
        printf '\n'
        unset -n command_ref
    done
    exit 0
fi

[[ -f /opt/ros/jazzy/setup.bash ]] || fail ROS "ROS Jazzy setup.bash is missing"
[[ -f "$workspace_dir/install/setup.bash" ]] || fail ROS "Build the workspace first: install/setup.bash is missing"
[[ -f "$workspace_dir/linorobot2_description/urdf/robots/$robot_base.urdf.xacro" ]] ||
    fail URDF "No URDF for LINOROBOT2_BASE=$robot_base"

# ROS setup scripts refer to optional unset variables; restore nounset after sourcing.
# ROS and USB device checks happen before launching any component.
set +u
source /opt/ros/jazzy/setup.bash
source "$workspace_dir/install/setup.bash"
set -u
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
for command_name in docker ros2 timeout setsid fuser; do
    command -v "$command_name" >/dev/null || fail PREFLIGHT "Missing command: $command_name"
done
for package in linorobot2_bringup ldlidar_stl_ros2 realsense2_camera \
               linorobot2_description robot_localization tf2_ros; do
    ros2 pkg prefix "$package" >/dev/null 2>&1 || fail PACKAGE "ROS package not found: $package"
done
for port in "$base_port" "$lidar_port"; do
    [[ -c "$port" ]] || fail USB "Serial device does not exist: $port"
    [[ -r "$port" && -w "$port" ]] || fail USB "No read/write permission on $port"
    if fuser -s "$port" 2>/dev/null; then
        printf 'Processes using %s:\n' "$port" >&2
        fuser -v "$port" >&2 || true
        fail USB "$port is already in use; stop the old Agent or LiDAR driver"
    fi
done
[[ "$base_port" != "$lidar_port" ]] || fail USB "Base and LiDAR cannot use the same port"
docker info >/dev/null 2>&1 || fail DOCKER "Cannot connect to Docker daemon"
docker image inspect "$agent_image" >/dev/null 2>&1 ||
    fail DOCKER "Agent image missing; run: docker pull $agent_image"

log_dir="$workspace_dir/build/real_warmup/$(date +%Y%m%d_%H%M%S)-$$"
mkdir -p "$log_dir"
printf 'Logs: %s\nPress Ctrl+C here to stop all five components.\n' "$log_dir"

start_component() {
    local key="$1"
    shift
    logs[$key]="$log_dir/${key,,}.log"
    setsid "$@" >"${logs[$key]}" 2>&1 </dev/null &
    pids[$key]=$!
    started+=("$key")
    printf '[START:%s] pid=%s log=%s\n' "$key" "${pids[$key]}" "${logs[$key]}"
}

check_alive() {
    local key="$1"
    kill -0 "${pids[$key]}" 2>/dev/null || fail "$key" "Process exited" "$key"
}

# A topic name alone is insufficient: require an actual message from each stage.
wait_for_field() {
    local stage="$1" owner="$2" topic="$3" field="$4" limit="$5" expected="${6:-}"
    local deadline=$((SECONDS + limit)) output value
    printf '[WAIT:%s] %s.%s (up to %ss)\n' "$stage" "$topic" "$field" "$limit"
    while ((SECONDS < deadline)); do
        check_alive "$owner"
        if output="$(timeout 4s ros2 topic echo "$topic" --once --field "$field" \
                --no-lost-messages 2>/dev/null)"; then
            value="$(printf '%s\n' "$output" | sed -n '/[^[:space:]-]/ {p;q;}')"
            if [[ -n "$value" ]]; then
                if [[ -n "$expected" && "$value" != "$expected" ]]; then
                    fail "$stage" "$topic.$field is '$value', expected '$expected'" "$owner"
                fi
                printf '[OK:%s] %s.%s=%s\n' "$stage" "$topic" "$field" "$value"
                PROBE_VALUE="$value"
                return 0
            fi
        fi
        sleep 1
    done
    fail "$stage" "No message on $topic within ${limit}s; check power, USB and the log above" "$owner"
}

start_component AGENT "${agent_cmd[@]}"
printf 'Power or reset the ESP now if it is not already sending data.\n'
wait_for_field BASE AGENT /odom/unfiltered header.frame_id 60

start_component LIDAR "${lidar_cmd[@]}"
wait_for_field LIDAR LIDAR /scan header.frame_id 25 laser

start_component CAMERA "${camera_cmd[@]}"
wait_for_field CAMERA_RGB CAMERA /camera/camera/color/image_raw encoding 45 rgb8
wait_for_field CAMERA_RGB CAMERA /camera/camera/color/image_raw width 20 424
wait_for_field CAMERA_RGB CAMERA /camera/camera/color/image_raw height 20 240
wait_for_field CAMERA_DEPTH CAMERA /camera/camera/aligned_depth_to_color/image_raw encoding 45 16UC1
wait_for_field CAMERA_DEPTH CAMERA /camera/camera/aligned_depth_to_color/image_raw width 20 424
wait_for_field CAMERA_DEPTH CAMERA /camera/camera/aligned_depth_to_color/image_raw height 20 240
wait_for_field CAMERA_INFO CAMERA /camera/camera/color/camera_info header.frame_id 20
camera_frame="$PROBE_VALUE"

start_component URDF "${description_cmd[@]}"
start_component EKF "${ekf_cmd[@]}"
wait_for_field ODOM EKF /odom header.frame_id 30 odom

tf_log="$log_dir/tf_check.log"
timeout 8s ros2 run tf2_ros tf2_echo base_link "$camera_frame" >"$tf_log" 2>&1 || true
if ! grep -q 'Translation:' "$tf_log"; then
    printf '\n--- TF check: %s ---\n' "$tf_log" >&2
    tail -n 35 "$tf_log" >&2
    show_log URDF
    show_log CAMERA
    fail TF "No base_link -> $camera_frame transform; inspect URDF and RealSense frame IDs"
fi
printf '[OK:TF] base_link -> %s\n' "$camera_frame"
printf '\n[READY] Agent, LD19, D435i, URDF, EKF and camera TF are live.\n'
printf 'No teleop, VLM, Nav2 or RL was started. Logs: %s\n' "$log_dir"

while true; do
    for key in "${started[@]}"; do check_alive "$key"; done
    sleep 2
done
