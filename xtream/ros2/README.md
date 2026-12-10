# ROS2

This branch sets up Xtream as a ROS2 Jazzy node in Docker, to run it live on your robot or bags.

Xtream runs on camera topics, with or without an IMU:
- **monocular** needs no calibration;
- **mono-inertial** is calibrated, and initialized with VI3.

## Build and run

From the repository root, with nothing else installed:

```bash
docker build -f docker/ros2/Dockerfile -t xtream-ros2 .
docker compose -f docker/ros2/compose.yaml run --rm xtream \
    ros2 launch xtream/ros2/xtream.launch.py mode:=mono image:=/camera/image_raw out_dir:=/out frames_dir:=/out/frames
```

**What the build fetches:** CLoSeR's loop detector and SALAD's checkpoint come from their authors, as
`scripts/download_checkpoints.py` does. The DA3 models and GeoCalib's weights download into the `xtream-cache` volume on
first run.

**On the host:** Docker with Compose, the NVIDIA driver and `nvidia-container-toolkit`, and the same `ROS_DOMAIN_ID` as the rest of your ROS2 graph.

The compose file runs with the host network and IPC. Outputs go to `docker/ros2/out` (mounted as `/out`), calibration
files to `docker/ros2/config` (`/config`). The container runs as user 1000, so its outputs are yours; if your user
ID differs, `export XTREAM_UID=$(id -u) XTREAM_GID=$(id -g)` first.

**Visualization:** open `xtream.rviz` in RViz 2 on the host, with the same `ROS_DOMAIN_ID`:

```bash
rviz2 -d xtream/ros2/xtream.rviz
```

It shows the trajectory, TF, the map and the newest window's points, in the `map` frame.

## Hardware requirements

The numbers below were measured on an RTX 5090 (32 GB) with the paper's datasets (EuRoC, KITTI, Oxford Spires,
ScaRF, VBR). Your camera, scenes and GPU will move them, but the requirements are:

| | Requirement | Measured |
|---|---|---|
| GPU | NVIDIA, amd64 (x86-64) host, driver for CUDA 12.8 (hardware like NVIDIA Jetson requires additional ARM setup) | RTX 5090 |
| GPU memory | 16 GB minimum, 24 GB recommended | peak 13–14 GB per run |
| Speed | real time if a 64-frame window runs before the next one fills; otherwise increase the stride (below) | 10 Hz cameras at every image, 20 Hz at stride 2, 30 Hz at stride 3 (loop-heavy stretches can still build a backlog that drains slowly) |
| Latency | a pose exists once its window has run: up to `61 · stride / f_cam + t_window` | 6–11 s when the node keeps up |

**Stride:** by default the node uses every image (`stride:=1`), which gives the paper's accuracy whatever the camera
rate. When your camera is faster than your GPU, it falls behind: no image is lost, but poses come later and later. To
run in real time, increase the stride, so the node uses every N-th image:

```bash
ros2 launch xtream/ros2/xtream.launch.py mode:=mono image:=/camera/image_raw stride:=2
```

The stride is fixed rather than adaptive, so runs are reproducible. Its cost is small: on EuRoC V1_01, ATE SE(3)
0.069 m at stride 2 against 0.059 m at stride 1.

**Latency:** Xtream gives the global, loop-closed trajectory and map, seconds behind the camera; for control, pair it
with the robot's own odometry.

## Modes and calibration

| | `mode:=mono` | `mode:=mono-inertial` |
|---|---|---|
| Topics | `image` | `image`, `imu` (+ optional `camera_info`) |
| Image messages | `sensor_msgs/Image` (`mono8`, `rgb8`, `bgr8`) or, with `compressed:=true`, `CompressedImage` | same |
| Images | as they come: distorted or not, any intrinsics (DA3 predicts them) | rectified (`image_proc`'s `image_rect`) |
| Calibration | none | `calib:=` Kalibr's `camchain-imucam.yaml` with `imu_calib:=` its `imu.yaml`, or a native YAML (flat keys, `xtream/live/calib.py`) |
| K | predicted | from `calib`, or from `camera_info`'s projection with `use_camera_info:=true` |

**Mono-inertial calibration conventions:** Kalibr's. `T_cam_imu` maps the IMU frame to the camera's optical frame,
and `t_imu = t_cam + timeshift_cam_imu`.

**Configuration:** every method setting comes from the mode's file (`configs/mono.yaml`,
`configs/mono_inertial.yaml`), or from `config:=` with your own YAML.

## Outputs and frames

| Topic | Type | Content |
|---|---|---|
| `~/path` | `nav_msgs/Path` | every frame's current pose, republished after every window and loop |
| `~/cloud` | `sensor_msgs/PointCloud2` | the map frames each window adds (xyz + rgb) |
| `~/map` | `sensor_msgs/PointCloud2` | the whole map, voxelised, republished after loops and every 10 windows |
| `/tf` | | `map → odom → camera`, or `→ base_frame` |

**Frames (REP-105):**
- The `map` frame is z-up. In mono-inertial, z comes from gravity. In monocular, it's relative to the first camera,
  so level only if the first camera was.
- `odom → camera` is continuous: it chains the graph's relative motion between successive windows.
- `map → odom` takes the loop-closure corrections and can jump.
- The camera frame is the image header's `frame_id`, an optical frame.
- With `base_frame:=base_link`, the node looks up `base_link → camera` in TF (from your URDF, e.g. via
  `robot_state_publisher`) and publishes `odom → base_link`. The camera frame must be the one your driver stamps
  its images with. The camera–IMU extrinsic still comes from the Kalibr calibration.

**On a robot with its own odometry:** its `odom → base_link` and its URDF's `base_link → camera` already exist, and
a TF frame can't have two parents. Set `frame_prefix:=xtream/` (as `robot_state_publisher`'s parameter): Xtream then
publishes `xtream/map → xtream/odom → xtream/base_link`, a tree apart from the robot's, while still reading the
robot's real frames from TF. Fuse its poses (TF or `~/path`) into your localization as you prefer; RViz's fixed
frame becomes `xtream/map`.

**Map points:** the base map's rule. Each map frame comes from the first window holding it, using that window's DA3
depth (every 4th pixel, confidence above the window's 25th percentile), placed with the current pose and metre. The
confidence rule is the only filter; `map_range_m:=X` additionally keeps only points within X m of their camera.

With `out_dir:=`, the node writes at the end:
- `est.txt`: TUM camera poses;
- `live.json`: image and IMU counts, and per-update latency;
- `backend_inputs.pkl`.

Frames are stored as files in `frames_dir` for the whole run, because loops reuse old frames: 0.3–1.5 MB per frame
on the datasets we tested.

## Replaying bags

A bag plays like a live sensor: start the node on its topics, then `ros2 bag play` it. Under load, DDS can drop a few messages, ensure the right settings for it.
