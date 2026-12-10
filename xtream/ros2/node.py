"""ROS 2 node: Xtream (`xtream.live.Stream`) on camera (+ IMU) topics.

In:
  image        sensor_msgs/Image (mono8, rgb8, bgr8), or CompressedImage with `compressed`
  imu          sensor_msgs/Imu (mono-inertial)
  camera_info  optional (mono-inertial, `use_camera_info`): K of the rectified images
Monocular is uncalibrated (frames as they come). Mono-inertial needs `calib` (Kalibr's camchain-imucam.yaml with
`imu_calib` its imu.yaml, or the native YAML of `xtream.live.calib`) and rectified images.

Out (every published frame prefixed by `frame_prefix`, to keep apart from the robot's own TF tree):
  ~/path   nav_msgs/Path, map frame: every frame's current pose, after every update
  /tf      map -> odom -> camera (the image header's frame), or -> base_frame (base_frame -> camera from TF, e.g.
           the robot's URDF)
  ~/cloud  sensor_msgs/PointCloud2, map frame: the map frames each window adds
  ~/map    the whole map, voxelised, after loops and every `map_every` windows
  out_dir  at the end (Ctrl-C, or `idle_finish_s` without images): est.txt, live.json, backend_inputs.pkl

Callbacks only store and stamp; the work runs in Stream's threads, publishing in the node's own.

    ros2 launch xtream/ros2/xtream.launch.py mode:=mono image:=/camera/image_raw
"""

import json
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, PointCloud2, PointField
from tf2_ros import TransformBroadcaster

from xtream.backend.sim3 import PM
from xtream.config import load_config
from xtream.live.calib import load_calib
from xtream.live.stream import Stream
from xtream.reconstruction.base_map import backproject, frame_colours

ENCODINGS = {"mono8": 1, "rgb8": 3, "bgr8": 3}


def ns_of(stamp):
    return stamp.sec * 10 ** 9 + stamp.nanosec


def stamp_of(ns):
    from builtin_interfaces.msg import Time
    return Time(sec=int(ns // 10 ** 9), nanosec=int(ns % 10 ** 9))


def transform_msg(T, parent, child, ns):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp_of(ns), parent, child
    t, q = m.transform.translation, m.transform.rotation
    t.x, t.y, t.z = map(float, T[:3, 3])
    q.x, q.y, q.z, q.w = map(float, Rotation.from_matrix(T[:3, :3]).as_quat())
    return m


def path_msg(poses, stamps, frame):
    m = Path()
    m.header.stamp, m.header.frame_id = stamp_of(stamps[len(poses) - 1]), frame
    P = np.stack(poses)
    for T, q, ns in zip(P, Rotation.from_matrix(P[:, :3, :3]).as_quat(), stamps):
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = stamp_of(ns), frame
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = map(float, q)
        m.poses.append(ps)
    return m


def cloud_msg(X, rgb, frame, ns):
    """xyz float32 and rgb (uint8) packed in a float32, RViz's convention."""
    m = PointCloud2()
    m.header.stamp, m.header.frame_id = stamp_of(ns), frame
    m.height, m.width = 1, len(X)
    m.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                for i, n in enumerate(("x", "y", "z", "rgb"))]
    m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 16, 16 * len(X), True
    c = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
    buf = np.empty((len(X), 4), np.float32)
    buf[:, :3], buf[:, 3] = X, c.view(np.float32)
    m.data = buf.tobytes()
    return m


def voxelise(X, rgb, v, max_points):
    """One point (the first) per voxel of size v, the voxel grown until at most `max_points` remain (indoor maps
    keep v, large outdoor ones coarsen). Surfaces: the count falls about as 1 / v^2."""
    while len(X):
        q = np.floor(X / v).astype(np.int64)
        q -= q.min(0)
        assert q.max() < 2 ** 21, "map extent over 2^21 voxels"
        _, idx = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2], return_index=True)
        if len(idx) <= max_points:
            return X[idx], rgb[idx]
        v *= max(1.25, np.sqrt(len(idx) / max_points))
    return X, rgb


class XtreamNode(Node):
    def __init__(self):
        super().__init__("xtream")
        p = lambda name, default: self.declare_parameter(name, default).value
        self.mode = p("mode", "mono")
        cfg = load_config(p("config", "") or self.mode)
        assert cfg["mode"] == self.mode, (cfg["mode"], self.mode)
        mi = self.mode == "mono-inertial"
        calib_path, imu_calib, use_info = p("calib", ""), p("imu_calib", ""), bool(p("use_camera_info", False))
        assert not mi or calib_path, "mono-inertial needs `calib`"
        self.stride, self.out_dir = int(p("stride", 1)), p("out_dir", "")
        # published frames: frame_prefix + map / odom / camera or base (as robot_state_publisher's frame_prefix). The
        # camera and base frames are looked up in the robot's TF under their own names (base -> camera, e.g. from its
        # URDF); a prefix keeps Xtream's tree apart from the robot's own odometry (no frame with two parents)
        self.prefix = p("frame_prefix", "")
        self.map_frame, self.odom_frame = self.prefix + p("map_frame", "map"), self.prefix + p("odom_frame", "odom")
        self.cam_frame, self.base_frame = p("camera_frame", ""), p("base_frame", "")
        # map points: the confidence rule only; map_range_m > 0 also caps their distance to the camera
        self.map_range, self.map_voxel = float(p("map_range_m", 0.0)), float(p("map_voxel_m", 0.05))
        self.map_max = int(p("map_max_points", 2_000_000))     # ~/map's budget: 16 bytes a point, 32 MB
        self.map_every, self.idle_finish = int(p("map_every", 10)), float(p("idle_finish_s", 0.0))
        compressed = bool(p("compressed", False))
        self.frames = os.path.join(p("frames_dir", "/tmp/xtream_frames"), time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.frames, exist_ok=True)

        calib = load_calib(calib_path, imu_calib) if mi else {}     # monocular: uncalibrated
        self.wait_info = mi and use_info
        if self.wait_info:      # rectified images: K from camera_info's projection, no distortion
            calib = dict(calib, K=None, distortion=[])
        # the published map frame (REP-103, z up). The graph's world in our axes (x forward, y right, z down per
        # camera; PM): with the IMU gravity-aligned, z up; without, the first camera's (z down), turned to x forward,
        # y left, z up (level if the first camera is). Poses are camera-to-world, OpenCV axes (optical frame).
        self.W_map = np.eye(4)
        self.W_map[:3, :3] = PM if mi else np.diag([1.0, -1.0, -1.0]) @ PM
        self.pix, self.aspect = cfg["map"]["pix"], cfg["canon_aspect"]
        self.max_gap = max(cfg["edges"]["gaps"])     # loop passes join windows further apart than any edge

        # state shared with Stream's threads
        self.lock, self.cv = threading.Lock(), threading.Condition()
        self.stamps, self.arrival, self.n_img, self.last_img, self.last_imu = [], [], 0, None, -1
        self.latest, self.map_due, self.windows_seen, self.updates, self.finished = None, False, 0, [], False
        self.map_in, self.map_pts = [], {}      # map inputs as handed out; frame -> (window, points, colours)
        self.odom, self.prev_new, self.T_cam_base = {}, None, None
        self.st = Stream(cfg, calib, on_update=self._on_update, on_map=self._on_map)

        # inputs: subscribed once their publisher exists, with its reliability (reliable: nothing dropped; best
        # effort only when the driver publishes best effort), deep queues
        self.pending = {"image": (CompressedImage, self._on_compressed, 2000) if compressed
                        else (Image, self._on_image, 2000)}
        if self.wait_info:
            self.pending["camera_info"] = (CameraInfo, self._on_info, 10)
        if mi:
            self.pending["imu"] = (Imu, self._on_imu, 20000)
        self.sub_timer = self.create_timer(0.2, self._subscribe)
        if self.base_frame:
            from tf2_ros import Buffer, TransformListener
            self.tf_buf = Buffer()
            self.tf_listener = TransformListener(self.tf_buf, self)
        if self.idle_finish > 0:
            self.create_timer(1.0, self._check_idle)
        self.pub_path = self.create_publisher(Path, "~/path", 1)
        self.pub_cloud = self.create_publisher(PointCloud2, "~/cloud", 10)
        self.pub_map = self.create_publisher(PointCloud2, "~/map", 1)
        self.tfb = TransformBroadcaster(self)
        threading.Thread(target=self._publisher, daemon=True).start()
        self.get_logger().info(f"xtream {self.mode}, stride {self.stride}, frames -> {self.frames}")

    # ---------------------------------------------------------------- input
    def _subscribe(self):
        """Subscribe each pending input whose topic has a publisher, matching its reliability."""
        for name, (typ, cb, depth) in list(self.pending.items()):
            pubs = self.get_publishers_info_by_topic(self.resolve_topic_name(name))
            if not pubs:
                continue
            best = any(q.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT for q in pubs)
            rel = ReliabilityPolicy.BEST_EFFORT if best else ReliabilityPolicy.RELIABLE
            self.create_subscription(typ, name, cb, QoSProfile(reliability=rel, history=HistoryPolicy.KEEP_LAST,
                                                               depth=depth))
            del self.pending[name]
            self.get_logger().info(f"subscribed {self.resolve_topic_name(name)} ({rel.name.lower()})")
        if not self.pending:
            self.sub_timer.cancel()

    def _on_info(self, msg):
        """Rectified images' K: camera_info's projection P (the first message; frames wait for it)."""
        if self.st.view.calib.get("K") is None:
            P = np.asarray(msg.p, float).reshape(3, 4)
            self.st.view.calib["K"] = P[:, :3].tolist()
            self.get_logger().info(f"K from camera_info: fx {P[0, 0]:.1f} fy {P[1, 1]:.1f}")

    def _take(self, msg):
        """Whether this image enters the stream (every stride-th, once K is known, stamps not going back)."""
        if self.wait_info and self.st.view.calib.get("K") is None:
            return False
        if self.stamps and ns_of(msg.header.stamp) < self.stamps[-1]:
            self.get_logger().warn("image stamp before the previous one: dropped", throttle_duration_sec=5.0)
            return False
        self.cam_frame = self.cam_frame or msg.header.frame_id or "camera"
        self.n_img, self.last_img = self.n_img + 1, time.monotonic()
        return (self.n_img - 1) % self.stride == 0

    def _add(self, msg, path):
        self.stamps.append(ns_of(msg.header.stamp))
        self.arrival.append(time.time())
        self.st.add_frame(self.stamps[-1], path)

    def _on_image(self, msg):
        if not self._take(msg):
            return
        import cv2
        enc = msg.encoding.lower()
        assert enc in ENCODINGS, f"unsupported encoding {msg.encoding} ({', '.join(ENCODINGS)})"
        ch = ENCODINGS[enc]
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * ch]
        a = a.reshape(msg.height, msg.width, ch)[..., ::-1 if enc == "rgb8" else 1]     # BGR for OpenCV
        path = os.path.join(self.frames, f"{len(self.stamps):06d}.png")
        cv2.imwrite(path, a, [cv2.IMWRITE_PNG_COMPRESSION, 1])     # lossless
        self._add(msg, path)

    def _on_compressed(self, msg):
        if not self._take(msg):
            return
        path = os.path.join(self.frames, f"{len(self.stamps):06d}.{'png' if 'png' in msg.format.lower() else 'jpg'}")
        with open(path, "wb") as f:
            f.write(bytes(msg.data))                                # the original bytes
        self._add(msg, path)

    def _on_imu(self, msg):
        t = ns_of(msg.header.stamp)
        if t <= self.last_imu:
            self.get_logger().warn("IMU stamp not after the previous one: dropped", throttle_duration_sec=5.0)
            return
        self.last_imu = t
        a, w = msg.linear_acceleration, msg.angular_velocity
        self.st.add_imu(t, (a.x, a.y, a.z), (w.x, w.y, w.z))

    def _check_idle(self):
        if self.last_img is not None and time.monotonic() - self.last_img > self.idle_finish:
            self.get_logger().info(f"no image for {self.idle_finish} s: finishing")
            self.finish()
            raise SystemExit

    # ---------------------------------------------------------------- from Stream's threads
    def _on_map(self, j, inputs):
        """Front end: window j's map inputs (the publisher back-projects them)."""
        with self.lock:
            self.map_in.append((j, inputs))

    def _on_update(self, kind, key, poses, log_metres):
        """Back end: the newest state, for the publisher thread (the back end never waits for it)."""
        self.windows_seen += kind == "win"
        loop = kind == "loop" and key[0] - key[1] > self.max_gap
        with self.cv:
            self.map_due |= loop or (kind == "win" and self.windows_seen % self.map_every == 0)
            self.latest = (kind, poses, log_metres, time.monotonic())
            self.cv.notify()

    # ---------------------------------------------------------------- output
    def _publisher(self):
        last_cloud = -1          # map frames up to this one already sent on ~/cloud
        while True:
            with self.cv:
                while self.latest is None:
                    self.cv.wait()
                (kind, poses, log_metres, t_in), due = self.latest, self.map_due
                self.latest, self.map_due = None, False
            # the graph's rotations drift from orthonormal (~1e-6); exact rigid poses, so map -> odom -> camera
            # chains back to the path
            P = np.stack(poses)
            P[:, :3, :3] = Rotation.from_matrix(P[:, :3, :3]).as_matrix()
            poses = list(self.W_map @ P)
            new = len(poses) - 1
            try:
                self.pub_path.publish(path_msg(poses, self.stamps, self.map_frame))
                self._publish_tf(poses, new)
                self._back_project()
                mf = {f: v for f, v in self.map_pts.items() if f <= new and v[0] < len(log_metres)}
                fresh = [f for f in mf if f > last_cloud]
                if fresh:
                    self.pub_cloud.publish(cloud_msg(*self._world(mf, fresh, poses, log_metres), self.map_frame,
                                                     self.stamps[new]))
                    last_cloud = max(fresh)
                if due and mf:
                    X, c = voxelise(*self._world(mf, sorted(mf), poses, log_metres), self.map_voxel, self.map_max)
                    self.pub_map.publish(cloud_msg(X, c, self.map_frame, self.stamps[new]))
            except Exception:
                if rclpy.ok():
                    raise
                return          # Ctrl-C shut ROS down: nothing more to publish (finish() still writes out_dir)
            with self.lock:
                self.updates.append(dict(kind=kind, newest_ns=int(self.stamps[new]),
                                         latency_s=time.time() - self.arrival[new], queue_s=time.monotonic() - t_in))

    def _publish_tf(self, poses, new):
        """map -> odom -> camera (or base): odom chains the graph's relative motion between successive newest frames
        (continuous); map -> odom takes the loop corrections."""
        if self.prev_new is None:
            self.odom[new] = poses[new]
        elif new != self.prev_new:
            h = self.prev_new
            self.odom[new] = self.odom[h] @ np.linalg.inv(poses[h]) @ poses[new]
        self.prev_new = new
        child, T_odom = self.cam_frame, self.odom[new]
        map_T_odom = poses[new] @ np.linalg.inv(T_odom)
        if self.base_frame and self.T_cam_base is None:
            self.T_cam_base = self._lookup_cam_base()
        if self.T_cam_base is not None:
            child, T_odom = self.base_frame, T_odom @ self.T_cam_base
        ns = self.stamps[new]
        self.tfb.sendTransform([transform_msg(map_T_odom, self.map_frame, self.odom_frame, ns),
                                transform_msg(T_odom, self.odom_frame, self.prefix + child, ns)])

    def _lookup_cam_base(self):
        """base_frame's pose in the camera frame, from TF (static: looked up once); None until available."""
        from rclpy.time import Time
        try:
            t = self.tf_buf.lookup_transform(self.cam_frame, self.base_frame, Time()).transform
        except Exception as e:
            self.get_logger().warn(f"no TF {self.cam_frame} <- {self.base_frame} yet ({type(e).__name__}): "
                                   f"publishing {self.cam_frame}", throttle_duration_sec=10.0)
            return None
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = (t.translation.x, t.translation.y, t.translation.z)
        return T

    def _back_project(self):
        """New map frames: camera-frame points (their window's unit) and colours, as the base map's export."""
        with self.lock:
            todo, self.map_in = self.map_in, []
        aspect = self.aspect if self.st.crop else None
        for j, z in todo:
            for f, depth, keep, K in zip(z["frames"], z["depth"], z["keep"], z["K"]):
                X = backproject(np.asarray(depth, np.float64), K, self.pix)
                ok = keep.reshape(-1) & (X[:, 2] > 0)
                hw = (int(round(2 * K[1, 2])), int(round(2 * K[0, 2])))     # DA3's principal point: the centre
                rgb = frame_colours(self.st.view.image_paths[f], hw, self.pix, aspect)
                self.map_pts[int(f)] = (j, X[ok].astype(np.float32), (rgb[ok] * 255).round().astype(np.uint8))

    def _world(self, mf, frames, poses, log_metres):
        """Map frames' points in the map frame: current pose and metre (within map_range_m of the camera, if set)."""
        X, C = [], []
        for f in frames:
            k, P, rgb = mf[f]
            Pm = P * np.exp(log_metres[k])
            keep = np.linalg.norm(Pm, axis=1) <= self.map_range if self.map_range > 0 else slice(None)
            X.append(Pm[keep] @ poses[f][:3, :3].T + poses[f][:3, 3])
            C.append(rgb[keep])
        return np.concatenate(X).astype(np.float32), np.concatenate(C)

    # ---------------------------------------------------------------- end
    def finish(self):
        """End of stream: the frames held run, then the final solve; est.txt (TUM, camera), backend_inputs.pkl and
        live.json in out_dir."""
        self.finished = True
        poses = self.st.finish()
        if self.out_dir:
            import pickle

            from xtream.io import save_tum
            os.makedirs(self.out_dir, exist_ok=True)
            save_tum(os.path.join(self.out_dir, "est.txt"), np.asarray(self.stamps, np.int64), np.stack(poses))
            with open(os.path.join(self.out_dir, "backend_inputs.pkl"), "wb") as f:     # as a batch run's
                B = self.st.B
                pickle.dump(dict(B.rec, metre_prior=dict(B.G.metre_prior), K_win=self.st.K_win), f)
            with self.lock:
                json.dump(dict(mode=self.mode, stride=self.stride, n_images=self.n_img, n_used=len(self.stamps),
                               n_imu=len(self.st.view.imu_times), windows=len(self.st.W), wall_s=self.st.wall,
                               t_win=self.st.rec["t_win"],
                               updates=self.updates), open(os.path.join(self.out_dir, "live.json"), "w"))
        return poses


def main():
    rclpy.init()
    node = XtreamNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    if not node.finished:
        node.finish()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
