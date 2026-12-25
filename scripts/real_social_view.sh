#!/usr/bin/env bash
# View real-robot perception and social zones using sensors already running.
# This script never starts the RL velocity controller or publishes /cmd_vel.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_dir="$(cd -- "$script_dir/.." && pwd)"
map_file="$workspace_dir/linorobot2_navigation/maps/map_real_vlm_rl.yaml"
nav_params="$workspace_dir/linorobot2_navigation/config/navigation.yaml"
rviz_config="$workspace_dir/linorobot2_navigation/rviz/linorobot2_navigation.rviz"
perception_params="$workspace_dir/social_perception/config/social_vlm_perception_real.yaml"
vlm_params="$workspace_dir/social_perception/config/social_vlm_interaction_real.yaml"
python_bin="$HOME/.venvs/vlm-rl/bin/python"
yolo_model="$workspace_dir/artifacts/yolo/yolo26n-pose_openvino_model"
vlm_model="$workspace_dir/artifacts/vlm/vlmrl-v1-4bit"
rl_model="$workspace_dir/artifacts/rl/vlm_rl_walking/final_model.zip"
rl_config="$workspace_dir/artifacts/rl/vlm_rl_walking/env_config.yaml"
log_dir="$workspace_dir/build/real_social_view/$(date +%Y%m%d_%H%M%S)-$$"
localization_params="$log_dir/localization_params.yaml"
dry_run=false

usage() {
    cat <<'EOF'
Usage: scripts/real_social_view.sh [--dry-run]

Requires the base, LD19, D435i, URDF and EKF to be running already. Starts
localization on map_real_vlm_rl.yaml, people tracking, the real VLM, the
social constraint field, and RViz. No RL policy is started.
Stop older AMCL/perception/VLM processes before running this script.
Press Ctrl+C to stop everything started by this script.
EOF
}

case "${1:-}" in
    '') ;;
    --dry-run) dry_run=true ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (($# > 1)); then usage >&2; exit 2; fi

localization_cmd=(ros2 launch nav2_bringup localization_launch.py
    "map:=$map_file" "params_file:=$localization_params" use_sim_time:=false)
perception_cmd=("$python_bin" "$workspace_dir/social_perception/scripts/social_vlm_perception.py"
    --ros-args --params-file "$perception_params"
    "-p" "yolo_model_path:=$yolo_model"
    -p rgb_topic:=/camera/camera/color/image_raw
    -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw
    -p camera_info_topic:=/camera/camera/color/camera_info
    -p target_frame:=odom)
vlm_cmd=("$python_bin" "$workspace_dir/social_perception/scripts/social_vlm_interaction.py"
    --ros-args --params-file "$vlm_params"
    -p mock_vlm:=false
    -p rgb_topic:=/camera/camera/color/image_raw
    "-p" "vlm_base_model:=$vlm_model"
    -p 'state_prompt:=For each colored bounding box in these four frames, classify the person as walking, waiting, or talking. Return only a 2D list of [color, state] pairs.')
field_cmd=("$python_bin" -c 'from social_rl.constraint_field_node import main; main()'
    --ros-args "-p" "model_path:=$rl_model" "-p" "env_config:=$rl_config"
    -p mock_fixed_waiting:=false)
rviz_cmd=(rviz2 -d "$rviz_config")

if [[ "$dry_run" == true ]]; then
    printf 'Map: %s\n' "$map_file"
    for name in localization perception vlm field rviz; do
        declare -n command_ref="${name}_cmd"
        printf '%s: ' "${name^^}"
        printf '%q ' "${command_ref[@]}"
        printf '\n'
        unset -n command_ref
    done
    exit 0
fi

fail_preflight() { printf '[FAIL:PREFLIGHT] %s\n' "$1" >&2; exit 1; }
[[ -f /opt/ros/jazzy/setup.bash ]] || fail_preflight 'ROS Jazzy is missing'
[[ -f "$workspace_dir/install/setup.bash" ]] || fail_preflight 'Workspace is not built'
for path in "$map_file" "${map_file%.yaml}.pgm" "$nav_params" "$rviz_config" \
            "$perception_params" "$vlm_params" "$python_bin" "$rl_model" "$rl_config" \
            "$vlm_model/model.safetensors"; do
    [[ -f "$path" ]] || fail_preflight "Missing file: $path"
done
[[ -d "$yolo_model" ]] || fail_preflight "Missing YOLO model: $yolo_model"

# ROS setup files may reference unset optional shell variables.
set +u
source /opt/ros/jazzy/setup.bash
source "$workspace_dir/install/setup.bash"
set -u
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
for command_name in ros2 rviz2 setsid timeout; do
    command -v "$command_name" >/dev/null || fail_preflight "Missing command: $command_name"
done

# The sensor stack is external to this script. Require real messages, not just
# topic names, before starting AMCL or perception. Frames are ROS TF frames;
# colour/depth encodings match the D435i profiles used by perception.
check_topic() {
    local stage="$1" topic="$2" field="$3" expected="$4"
    local output
    output="$(timeout 12s ros2 topic echo "$topic" --once --field "$field" \
        --no-lost-messages 2>/dev/null)" ||
        fail_preflight "$stage: no message on $topic ($field); start the sensor stack first"
    # ros2 topic echo can print a sample-loss notice before the scalar field.
    # Match the complete field value instead of assuming it is the first line.
    if ! printf '%s\n' "$output" | grep -Fxq "$expected"; then
        fail_preflight "$stage: $topic.$field did not equal '$expected'; output: $output"
    fi
    printf '[READY:%s] %s.%s=%s\n' "$stage" "$topic" "$field" "$expected"
}

check_topic ODOM /odom header.frame_id odom
check_topic LIDAR /scan header.frame_id laser
check_topic RGB /camera/camera/color/image_raw encoding rgb8
check_topic DEPTH /camera/camera/aligned_depth_to_color/image_raw encoding 16UC1
check_topic CAMERA_INFO /camera/camera/color/camera_info header.frame_id camera_color_optical_frame

tf_check="$(timeout 8s ros2 run tf2_ros tf2_echo odom camera_color_optical_frame 2>&1)" || true
[[ "$tf_check" == *'Translation:'* ]] ||
    fail_preflight 'TF odom -> camera_color_optical_frame is unavailable'
printf '[READY:TF] odom -> camera_color_optical_frame\n'

# Existing nodes would make readiness checks ambiguous and can create two
# map->odom publishers or duplicate social markers.
for node in /map_server /amcl /social_vlm_perception /social_vlm_interaction \
            /social_rl_constraint_field; do
    if timeout 6s ros2 node list 2>/dev/null | grep -Fqx "$node"; then
        fail_preflight "Node $node is already running; stop the older stack first"
    fi
done

mkdir -p "$log_dir"
# This Nav2 version reads yaml_filename from the params file even when map:=
# is supplied. Generate a run-local copy so the source navigation YAML stays
# intact and map_server cannot fall back to its turtlebot3_world.yaml default.
awk -v map="$map_file" '
    /^map_server:$/ { in_map_server = 1 }
    in_map_server && /^    yaml_filename:/ {
        print "    yaml_filename: \"" map "\""
        replacements++
        next
    }
    in_map_server && /^[^[:space:]#]/ && !/^map_server:$/ { in_map_server = 0 }
    { print }
    END { if (replacements != 1) exit 1 }
' "$nav_params" > "$localization_params" ||
    fail_preflight "Expected exactly one map_server.yaml_filename in $nav_params"
grep -Fqx "    yaml_filename: \"$map_file\"" "$localization_params" ||
    fail_preflight 'Generated localization params do not contain the selected map'
declare -A pids=()
declare -A logs=()
started=()
stopping=false

show_log() {
    local name="$1"
    printf '\n--- %s: %s ---\n' "$name" "${logs[$name]}" >&2
    tail -n 35 "${logs[$name]}" >&2 || true
}

stop_all() {
    local name pid i
    [[ "$stopping" == false ]] || return
    stopping=true
    ((${#started[@]})) || return
    printf '\n[STOP] Stopping processes started by this script...\n'
    for ((i=${#started[@]}-1; i>=0; i--)); do
        name="${started[i]}"
        pid="${pids[$name]}"
        kill -INT -- "-$pid" 2>/dev/null || true
    done
    sleep 2
    for ((i=${#started[@]}-1; i>=0; i--)); do
        name="${started[i]}"
        pid="${pids[$name]}"
        kill -TERM -- "-$pid" 2>/dev/null || true
    done
    printf '[STOP] Logs: %s\n' "$log_dir"
}
trap stop_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

fail() {
    local stage="$1" reason="$2" owner="$3"
    printf '[FAIL:%s] %s\n' "$stage" "$reason" >&2
    show_log "$owner"
    printf 'All logs: %s\n' "$log_dir" >&2
    exit 1
}

start_component() {
    local name="$1"
    shift
    logs[$name]="$log_dir/${name,,}.log"
    setsid "$@" >"${logs[$name]}" 2>&1 </dev/null &
    pids[$name]=$!
    started+=("$name")
    printf '[START:%s] pid=%s log=%s\n' "$name" "${pids[$name]}" "${logs[$name]}"
}

check_alive() {
    local name="$1"
    kill -0 "${pids[$name]}" 2>/dev/null || fail "$name" 'Process exited' "$name"
}

wait_for_log() {
    local stage="$1" owner="$2" pattern="$3" seconds="$4"
    local deadline=$((SECONDS + seconds))
    printf '[WAIT:%s] up to %ss\n' "$stage" "$seconds"
    while ((SECONDS < deadline)); do
        check_alive "$owner"
        if grep -Fq "$pattern" "${logs[$owner]}"; then
            printf '[READY:%s]\n' "$stage"
            return 0
        fi
        if grep -Eq '\[FAIL:|\[ERROR\]|\[FATAL\]' "${logs[$owner]}"; then
            fail "$stage" 'Startup error in log' "$owner"
        fi
        sleep 2
    done
    fail "$stage" "No readiness message after ${seconds}s" "$owner"
}

wait_for_active() {
    local node="$1" seconds="$2" deadline
    deadline=$((SECONDS + seconds))
    while ((SECONDS < deadline)); do
        check_alive LOCALIZATION
        if timeout 5s ros2 lifecycle get "$node" 2>/dev/null | grep -Eq '^active \['; then
            printf '[READY:%s] lifecycle active\n' "$node"
            return 0
        fi
        if grep -Eq 'Failed to load map yaml|Failed to bring up all requested nodes' \
                "${logs[LOCALIZATION]}"; then
            fail LOCALIZATION 'Map or AMCL failed to start' LOCALIZATION
        fi
        sleep 2
    done
    fail LOCALIZATION "$node did not become active after ${seconds}s" LOCALIZATION
}

wait_for_node() {
    local stage="$1" owner="$2" node="$3" seconds="$4"
    local deadline
    deadline=$((SECONDS + seconds))
    while ((SECONDS < deadline)); do
        check_alive "$owner"
        if timeout 5s ros2 node list 2>/dev/null | grep -Fqx "$node"; then
            printf '[READY:%s] %s\n' "$stage" "$node"
            return 0
        fi
        sleep 2
    done
    fail "$stage" "$node did not appear after ${seconds}s" "$owner"
}

printf 'Map: %s\nLogs: %s\n' "$map_file" "$log_dir"
start_component LOCALIZATION "${localization_cmd[@]}"
wait_for_log MAP LOCALIZATION "Loading yaml file: $map_file" 45
wait_for_active /map_server 45
wait_for_active /amcl 45

start_component PERCEPTION "${perception_cmd[@]}"
wait_for_node PERCEPTION PERCEPTION /social_vlm_perception 60

start_component VLM "${vlm_cmd[@]}"
wait_for_log VLM VLM 'VLM ready via Unsloth:' 180

start_component FIELD "${field_cmd[@]}"
wait_for_node FIELD FIELD /social_rl_constraint_field 45

start_component RVIZ "${rviz_cmd[@]}"
sleep 3
check_alive RVIZ
printf '\n[READY] Map, perception, VLM, social field and RViz started.\n'
printf 'Set the actual robot pose with RViz 2D Pose Estimate.\n'
printf 'RViz shows D435i RGB, VLM input, and labelled social zones.\n'
printf 'RL motion policy is OFF. Press Ctrl+C here to stop this stack.\n'

while true; do
    for name in "${started[@]}"; do check_alive "$name"; done
    sleep 2
done
