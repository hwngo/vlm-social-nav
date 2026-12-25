#!/usr/bin/env bash

# Resolve workspace relative to this script.
WORKSPACE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

source /opt/ros/humble/setup.bash
source "$WORKSPACE/install/setup.bash"

set -euo pipefail
cd "$WORKSPACE"

# Keep this simulation separate from the real robot.
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1

MODEL_PATH="${MODEL_PATH:-$HOME/social_rl_runs/20261216_120419_vlm_rl_walking/final_model.zip}"
VLM_PATH="$WORKSPACE/vlmrl-4bit-98.88%-nb-ver2"
YOLO_PATH="$WORKSPACE/yolo26n-pose_openvino_model"
# Keep the Gazebo window off and leave the discrete GPU available for Qwen.
# Set GUI=true or GPU_RENDER=true explicitly to compare rendering performance.
GUI="${GUI:-false}"
GPU_RENDER="${GPU_RENDER:-false}"
RVIZ="${RVIZ:-true}"
# Wall-clock seconds: allow CPU/disk/GPU load to settle between ready stages.
STARTUP_PAUSE_SECONDS="${STARTUP_PAUSE_SECONDS:-5}"
STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-600}"
export GAZEBO_MODEL_DATABASE_URI=""
# Bound common numerical thread pools; this does not cap Gazebo/OpenVINO threads.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

LOG_DIR="$WORKSPACE/log/social_sim_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

# Check local resources before starting any process.
for file in \
    "$MODEL_PATH" \
    "$(dirname -- "$MODEL_PATH")/env_config.yaml" \
    "$VLM_PATH/config.json"
do
    if [[ ! -f "$file" ]]; then
        echo "Missing file: $file" >&2
        exit 1
    fi
done

if [[ ! -d "$YOLO_PATH" ]]; then
    echo "Missing YOLO directory: $YOLO_PATH" >&2
    exit 1
fi

command -v setsid >/dev/null

# Fail before loading any model if a previous Gazebo session still owns the port.
python3 - <<'PY'
import socket
import sys
with socket.socket() as server:
    try:
        server.bind(('0.0.0.0', 11345))
    except OSError as error:
        sys.exit(f'Gazebo port 11345 is unavailable: {error}. Stop the old session first.')
PY

PIDS=()
NAMES=()
# Inherited by every child, including helpers that create a new process group.
# A unique tag lets cleanup find this run's orphaned children without pkill.
export SOCIAL_SIM_SESSION="${LOG_DIR}:$$"

cleanup() {
    trap - EXIT
    trap '' INT TERM
    echo
    echo "Stopping simulation..."

    # Stop owned process groups plus tagged descendants that detached from
    # them. Rescan on escalation so newly orphaned/restarted children are found.
    python3 - "${PIDS[@]}" <<'PY'
import os
from pathlib import Path
import signal
import sys
import time

tag = ('SOCIAL_SIM_SESSION=' + os.environ['SOCIAL_SIM_SESSION']).encode()
groups = [int(pid) for pid in sys.argv[1:]]
excluded = {os.getpid(), os.getppid()}

def owned_processes():
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) in excluded:
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            stat = (entry / 'stat').read_text().split(') ', 1)[1].split()
            if stat[0] == 'Z':
                continue
            if (int(stat[2]) in groups
                    or tag in (entry / 'environ').read_bytes().split(b'\0')):
                found.append((int(entry.name), stat[19]))
        except (OSError, ValueError, IndexError):
            continue
    return found

for sig, grace in ((signal.SIGINT, 5), (signal.SIGTERM, 5), (signal.SIGKILL, 2)):
    targets = owned_processes()
    if not targets:
        break
    print(f'{sig.name}: stopping {len(targets)} simulation process(es).', flush=True)
    for pid, started in targets:
        try:
            # Validate start time before signalling, guarding against PID reuse.
            current = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
            if current[19] == started:
                os.kill(pid, sig)
        except (OSError, ValueError, IndexError):
            pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and owned_processes():
        time.sleep(0.2)

remaining = owned_processes()
if remaining:
    print('Still exiting (possibly blocked in the kernel): '
          + ', '.join(str(pid) for pid, _ in remaining), file=sys.stderr)
else:
    print('All simulation processes stopped.', flush=True)
PY
    echo "Logs: $LOG_DIR"
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start() {
    local name="$1"
    shift

    # A separate group lets cleanup stop only this script's processes.
    setsid "$@" >"$LOG_DIR/$name.log" 2>&1 &
    PIDS+=("$!")
    NAMES+=("$name")

    echo "Started $name: PID $! → $LOG_DIR/$name.log"
}

# Log markers are emitted only after model/first-frame initialization. Gazebo
# additionally needs advancing clock and real sensor messages, not just a PID.
# Check earlier processes too: a dead node must not leave a partial pipeline.
wait_stage() {
    local stage="$1" marker="$2" timeout="$3"
    echo "Waiting for $stage... (logs: $LOG_DIR)"
    python3 - "$stage" "$marker" "$timeout" "$LOG_DIR" "${PIDS[@]}" <<'PY'
import os
from pathlib import Path
import sys
import time

stage, marker, timeout, log_dir = sys.argv[1:5]
pids = [int(value) for value in sys.argv[5:]]
timeout = float(timeout)
if timeout < 0:
    sys.exit('Startup timeout must be >= 0 seconds.')
start = time.monotonic()
next_report = start + 15.0
fatal = ('process has died', 'Traceback (most recent call last)',
         'Failed to initialize QwenLoraBackend', 'CUDA out of memory',
         'std::bad_alloc')
node = None
counts = {}
clock_values = []

if stage == 'gazebo':
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image
    rclpy.init()
    node = rclpy.create_node('social_sim_startup_check')

    def callback(name):
        def receive(message):
            counts[name] = counts.get(name, 0) + 1
            if name == 'clock':
                clock_values.append(message.clock.sec + message.clock.nanosec * 1e-9)
                del clock_values[:-2]
        return receive

    for name, msg_type, topic in (
        ('clock', Clock, '/clock'),
        ('rgb', Image, '/camera/color/image_raw'),
        ('depth', Image, '/camera/depth/image_raw'),
        ('odom', Odometry, '/odom'),
    ):
        node.create_subscription(msg_type, topic, callback(name), qos_profile_sensor_data)

try:
    while True:
        for pid in pids:
            try:
                os.kill(pid, 0)
                # A launcher can exit while its child groups remain alive.
                if Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1][0] == 'Z':
                    raise ProcessLookupError
            except (ProcessLookupError, FileNotFoundError):
                sys.exit(f'Process {pid} stopped while waiting for {stage}. See {log_dir}.')
        logs = {}
        for path in Path(log_dir).glob('*.log'):
            with path.open('rb') as handle:
                handle.seek(max(0, path.stat().st_size - 65536))
                logs[path.stem] = handle.read().decode('utf-8', errors='replace')
            if any(error in logs[path.stem] for error in fatal):
                sys.exit(f'Failure detected in {path}. Stop here and inspect that log.')

        if node is not None:
            import rclpy
            rclpy.spin_once(node, timeout_sec=0.2)
            ready = (all(counts.get(name, 0) >= 2 for name in ('clock', 'rgb', 'depth', 'odom'))
                     and len(clock_values) == 2 and clock_values[-1] > clock_values[-2])
        else:
            ready = bool(marker) and marker in logs.get(stage, '')
            time.sleep(0.5)
        if ready:
            print(f'{stage}: ready.', flush=True)
            break
        if stage != 'running' and time.monotonic() >= next_report:
            print(f'Still waiting for {stage}: {time.monotonic() - start:.0f}s, '
                  f'sensor messages={counts}. Logs: {log_dir}', flush=True)
            next_report = time.monotonic() + 15.0
        if timeout and time.monotonic() - start >= timeout:
            sys.exit(f'Timed out waiting for {stage}; received={counts}. See {log_dir}.')
except KeyboardInterrupt:
    sys.exit(130)
finally:
    if node is not None:
        node.destroy_node()
        rclpy.shutdown()
PY
}

settle() {
    echo "Settling for $STARTUP_PAUSE_SECONDS wall seconds before the next stage..."
    sleep "$STARTUP_PAUSE_SECONDS"
}

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "Logs: $LOG_DIR"
echo "Sequential startup: Gazebo -> YOLO -> Qwen -> RL -> RViz -> actors"

start gazebo \
    ros2 launch linorobot2_gazebo gazebo.launch.py \
    world:="$WORKSPACE/linorobot2_gazebo/worlds/bookstore.world" \
    run_ekf:=true \
    gpu_render:="$GPU_RENDER" \
    gui:="$GUI" \
    rviz:=false \
    social_safety:=false \
    paused:=false

wait_stage gazebo "" "$STARTUP_TIMEOUT_SECONDS"
settle

start perception \
    ros2 run social_perception social_vlm_perception.py --ros-args \
    --params-file "$WORKSPACE/social_perception/config/social_vlm_perception.yaml" \
    -p use_sim_time:=true \
    -p yolo_model_path:="$YOLO_PATH" \
    -p yolo_device:=cpu \
    -p target_frame:=odom \
    -p odom_topic:=/odom \
    -p use_motion_kalman:=true \
    -p motion_position_std_m:=0.10 \
    -p motion_acceleration_std_mps2:=1.5 \
    -p motion_gate_squared:=9.21 \
    -p motion_max_speed_mps:=3.0 \
    -p tracking_timeout:=6.0

wait_stage perception "SẴN SÀNG: camera + YOLO hoạt động" "$STARTUP_TIMEOUT_SECONDS"
settle

start vlm \
    ros2 run social_perception social_vlm_interaction.py --ros-args \
    --params-file "$WORKSPACE/social_perception/config/social_vlm_interaction_real.yaml" \
    -p use_sim_time:=true \
    -p mock_vlm:=false \
    -p enable_vlm:=true \
    -p 'vlm_adapter_path:=""' \
    -p vlm_base_model:="$VLM_PATH"

wait_stage vlm "VLM ready via Unsloth:" "$STARTUP_TIMEOUT_SECONDS"
settle

start rl \
    ros2 launch social_rl rl_agent.launch.py \
    sim:=true \
    people:=perception \
    localization:=true \
    map:="$WORKSPACE/linorobot2_navigation/maps/bookstore.yaml" \
    rviz:=false \
    zones:=true \
    mock_fixed_waiting:=false \
    mock_walking_gt:=false \
    model_path:="$MODEL_PATH"

wait_stage rl "Waiting on /rl_goal_pose." "$STARTUP_TIMEOUT_SECONDS"
settle

if [[ "$RVIZ" == true ]]; then
    start rviz \
        ros2 run rviz2 rviz2 \
        -d "$WORKSPACE/install/linorobot2_navigation/share/linorobot2_navigation/rviz/linorobot2_navigation.rviz" \
        --ros-args -p use_sim_time:=true -r /goal_pose:=/rl_goal_pose
    wait_stage rviz "Stereo is NOT SUPPORTED" "$STARTUP_TIMEOUT_SECONDS"
    settle
fi

# Releasing people last keeps Qwen idle while Torch/RViz are loading.
start actors \
    ros2 launch social_navigation social_sim.launch.py \
    scenario:=crossing \
    wait_for_perception:=true
wait_stage actors 'Spawned "crossing" scenario' "$STARTUP_TIMEOUT_SECONDS"

echo
echo "Simulation processes started."
echo "In RViz, set Fixed Frame to map and use 2D Pose Estimate to initialize AMCL."
echo "Press Ctrl+C to stop."

# Continue checking for launcher/child failures after startup too.
wait_stage running "" 0
