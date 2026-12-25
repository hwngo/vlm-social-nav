# Local Humble container

This setup uses Ubuntu 22.04 and ROS Humble inside Docker. Host ROS Jazzy
and the existing build/install/log directories are not used or modified.
Source is mounted read-only at `/repo`; generated files are kept under
`.humble-local/` on the host and `/work` in the container.
Build/install use `build-humble` and `install-humble`, without symlink-install:
the Gazebo configure step writes generated worlds into the install tree, so
symlinking that directory back to read-only source breaks later rebuilds.

Run from this repository:

```bash
./docker/humble-local.sh image
./docker/humble-local.sh build
./docker/humble-local.sh shell
```

The shell sources ROS Humble and the isolated workspace automatically.
Use it instead of sourcing the Humble path on the host.

Run one command without opening a shell:

```bash
./docker/humble-local.sh exec ros2 pkg prefix social_navigation
./docker/humble-local.sh exec ros2 launch linorobot2_gazebo gazebo.launch.py gui:=false run_ekf:=true
```

Containers use host networking, localhost-only ROS discovery and domain 73.
Use the same `VLM_ROS_DOMAIN_ID` in every container if overriding it. This
keeps the default ROS domain used by other robot workspaces separate.
Gazebo uses its own master URI `http://127.0.0.1:11373`.

GPU and desktop access are optional:

```bash
VLM_GPU=1 ./docker/humble-local.sh exec nvidia-smi
VLM_GPU=1 VLM_GUI=1 ./docker/humble-local.sh shell
```

GUI requires an accessible X11/XWayland display and an Xauthority cookie.
The helper does not change display access controls.

This image provides ROS, Nav2, Gazebo Classic and build dependencies. It
does not install PyTorch, YOLO, Transformers or RL Python requirements and
does not download VLM checkpoints or an RL policy. Building the workspace
alone does not demonstrate VLM/RL runtime readiness. GPU inference needs
an appropriate PyTorch/CUDA environment as a separate step.

To leave a shell, run `exit`. The container is removed automatically;
build output remains in `.humble-local/`.

## Verified locally (2026-12-18)

- Image build completed; all eight selected workspace packages built.
- The Gazebo map-generation step completed after pinning trimesh to 4.4.9.
- NVIDIA runtime exposed the RTX 5060 Laptop GPU inside the container.
- A temporary minimal world published an actual `/clock` message through
  `libgazebo_ros_init.so` (0.1 seconds observed).
- The repository's default `talking_train.world` did not reach a confirmed
  working simulation during the timed smoke test: Gazebo reported duplicate
  actor element names and missing meshes/textures; robot spawn did not finish.
  These are separate from the resolved ROS environment/build issue. No world,
  asset, navigation behavior or safety parameter was edited.
- VLM/RL Python requirements and model checkpoints remain uninstalled.

Detailed default-world smoke-test output is in
`.humble-local/gazebo-smoke.log`; minimal-world output is in
`.humble-local/gazebo-empty-smoke.log`.
