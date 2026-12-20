#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image=vlm-social-nav:humble-local
case "${1:-shell}" in
  image)
    docker build -t "$image" --build-arg LOCAL_UID="$(id -u)" --build-arg LOCAL_GID="$(id -g)" \
      -f "$repo_dir/docker/Dockerfile.humble-local" "$repo_dir/docker"
    ;;
  build|shell|exec)
    action="${1:-shell}"
    shift || true
    mkdir -p "$repo_dir/.humble-local"
    opts=(--rm --init --network host --user "$(id -u):$(id -g)"
      --mount "type=bind,src=$repo_dir,dst=/repo,readonly"
      --mount "type=bind,src=$repo_dir/.humble-local,dst=/work"
      -e HOME=/work -e ROS_DOMAIN_ID="${VLM_ROS_DOMAIN_ID:-73}"
      -e ROS_LOCALHOST_ONLY=1 -e CMAKE_BUILD_PARALLEL_LEVEL=2
      -e GAZEBO_MASTER_URI=http://127.0.0.1:11373)
    if [[ -t 0 && -t 1 ]]; then opts+=(-it); fi
    if [[ "${VLM_GPU:-0}" == 1 ]]; then
      opts+=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute)
    fi
    if [[ "${VLM_GUI:-0}" == 1 ]]; then
      opts+=(-e DISPLAY="${DISPLAY:?DISPLAY is required}" -e QT_X11_NO_MITSHM=1
        --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly)
      auth_file="${XAUTHORITY:-$HOME/.Xauthority}"
      if [[ -f "$auth_file" ]]; then
        opts+=(--mount "type=bind,src=$auth_file,dst=/tmp/vlm-xauthority,readonly"
          -e XAUTHORITY=/tmp/vlm-xauthority)
      fi
    fi
    if [[ "$action" == build ]]; then
      docker run "${opts[@]}" "$image" bash -c '
        source /opt/ros/humble/setup.bash
        colcon --log-base /work/log build --base-paths \
          /repo/social_perception /repo/social_navigation /repo/social_rl \
          /repo/linorobot2_navigation /repo/linorobot2_description \
          /repo/linorobot2_gazebo /repo/linorobot2_base /repo/linorobot2_control \
          --build-base /work/build-humble --install-base /work/install-humble \
          --executor sequential --parallel-workers 2 \
          --cmake-args -DCMAKE_BUILD_TYPE=Release
      '
    else
      if [[ "$action" == shell ]]; then set -- bash; fi
      docker run "${opts[@]}" "$image" bash -c '
        source /opt/ros/humble/setup.bash
        if [[ -f /work/install-humble/setup.bash ]]; then source /work/install-humble/setup.bash; fi
        exec "$@"
      ' bash "$@"
    fi
    ;;
  *) echo "Usage: $0 {image|build|shell|exec COMMAND...}" >&2; exit 2 ;;
esac
