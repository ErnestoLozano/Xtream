"""ros2 launch xtream/ros2/xtream.launch.py mode:=mono image:=/camera/image_raw
   ros2 launch xtream/ros2/xtream.launch.py mode:=mono-inertial image:=/cam0/image_rect imu:=/imu0 \
       calib:=camchain-imucam.yaml imu_calib:=imu.yaml [camera_info:=/cam0/camera_info use_camera_info:=true]"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, Shutdown
from launch.substitutions import LaunchConfiguration

ARGS = {"mode": "mono", "config": "",       # config: a YAML file instead of the mode's (configs/mono*.yaml)
        "image": "/camera/image_raw", "imu": "/imu", "camera_info": "/camera/camera_info",
        "compressed": "false", "calib": "", "imu_calib": "", "use_camera_info": "false", "stride": "1",
        "base_frame": "",           # publish base_frame's pose (base_frame -> camera from TF, e.g. the URDF)
        "frame_prefix": "",         # prefix of the published frames (e.g. xtream/): apart from the robot's own TF
        "frames_dir": "/tmp/xtream_frames", "out_dir": "",
        "map_range_m": "0.0",       # > 0: map points within this distance of their camera only (0: no cap)
        "idle_finish_s": "0.0"}     # bag replays: finish after this long without an image (0: on Ctrl-C only)
PARAMS = ("mode", "config", "compressed", "calib", "imu_calib", "use_camera_info", "stride", "base_frame",
          "frame_prefix", "frames_dir", "out_dir", "map_range_m", "idle_finish_s")


def _node(context):
    v = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    cmd = ["python3", "-m", "xtream.ros2.node", "--ros-args", "-r", "__node:=xtream"]
    cmd += [x for p in PARAMS if v[p] for x in ("-p", f"{p}:={v[p]}")]     # empty arguments: node defaults
    cmd += [x for t in ("image", "imu", "camera_info") for x in ("-r", f"{t}:={v[t]}")]
    # the launch ends with the node. On Ctrl-C the node runs the frames it holds (its last windows, ~10-60 s) and
    # writes its outputs: launch's default 5 s before SIGTERM would cut that short
    return [ExecuteProcess(cmd=cmd, output="screen", on_exit=Shutdown(), sigterm_timeout="600", sigkill_timeout="10")]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=d) for k, d in ARGS.items()]
                             + [OpaqueFunction(function=_node)])
