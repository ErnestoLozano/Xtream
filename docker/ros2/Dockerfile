# Xtream's ROS 2 node: ROS 2 Jazzy (Ubuntu 24.04, Python 3.12) + Xtream. The CUDA runtime comes with the torch
# wheels: the host needs the NVIDIA driver and nvidia-container-toolkit. From the repository root:
#   docker build -f docker/ros2/Dockerfile -t xtream-ros2 .
# CLoSeR's loop detector and SALAD's checkpoint are fetched from their authors at build time (not redistributed);
# the DA3 models and GeoCalib's weights download on first use into /cache: mount a volume there. Runs as any user
# (compose.yaml: yours), so nothing written depends on a home directory.
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-venv python3-pip ros-jazzy-tf2-ros libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# a venv that still sees ROS's system packages (rclpy, message types)
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
COPY docker/ros2/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY . /ws/Xtream
WORKDIR /ws/Xtream
RUN pip install --no-cache-dir --no-deps -e . && python scripts/download_checkpoints.py --skip_da3
RUN mkdir -m 1777 /cache
ENV HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface TORCH_HOME=/cache/torch MPLCONFIGDIR=/tmp/matplotlib
# docker stop = Ctrl-C: ros2 launch (PID 1) handles SIGINT only
STOPSIGNAL SIGINT
ENTRYPOINT ["/ws/Xtream/docker/ros2/entrypoint.sh"]
CMD ["bash"]
