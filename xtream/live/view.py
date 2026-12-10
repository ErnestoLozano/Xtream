"""`FrontEndView` on a stream: frames and IMU samples appended as they arrive."""

import threading

import numpy as np
import torch

from xtream.data.base import M_CAM, FrontEndView, load_images, target_resolution


class _Grow:
    """An append-only array; `view()` is the rows so far (later appends never change it)."""

    def __init__(self, width, dtype):
        self.a, self.n = np.empty((1024,) + width, dtype), 0

    def append(self, row):
        if self.n == len(self.a):
            self.a = np.concatenate([self.a, np.empty_like(self.a)])
        self.a[self.n] = row
        self.n += 1

    def view(self):
        return self.a[: self.n]


class LiveView(FrontEndView):
    """The back end's view of a live stream. Frames are image files (`add_frame`), so every network reads them as
    it reads a dataset's. `calib` (see `xtream.live.calib`): K (3x3, pixels of the files) and optionally size (W, H)
    the K refers to; T_cam_imu (4x4, IMU -> camera, OpenCV axes), timeshift_ns (t_imu = t_cam + timeshift), noise
    (acc_density, gyro_density, acc_walk, gyro_walk), gravity. Without T_cam_imu the view has no IMU."""

    def __init__(self, calib, pixel_limit=255000):
        self.calib, self.pixel_limit = calib, pixel_limit
        self.has_imu = calib.get("T_cam_imu") is not None
        self._T_cam_imu = np.asarray(calib["T_cam_imu"] if self.has_imu else np.eye(4), float)
        self._R = np.linalg.inv(self._T_cam_imu)[:3, :3] @ M_CAM.T
        self._shift = int(calib.get("timeshift_ns", 0))
        nz = calib["noise"] if self.has_imu else dict.fromkeys(("acc_density", "gyro_density", "acc_walk",
                                                                "gyro_walk"), np.nan)
        self.IMU_ACC_NOISE_DENSITY = float(nz["acc_density"])
        self.IMU_GYRO_NOISE_DENSITY = float(nz["gyro_density"])
        self.IMU_ACC_RANDOM_WALK = float(nz["acc_walk"])
        self.IMU_GYRO_RANDOM_WALK = float(nz["gyro_walk"])
        self.GRAVITY_WORLD = np.array([0.0, 0.0, -float(calib.get("gravity", 9.81))])
        self.image_paths = []
        self.t0_ns, self.W, self.H, self.K = None, None, None, None
        self._cam_ns, self._cam = _Grow((), np.int64), _Grow((), np.float64)
        self._imu_t, self._a, self._g = _Grow((), np.float64), _Grow((3,), np.float64), _Grow((3,), np.float64)
        self._pending = []                  # IMU samples before the first frame (no clock origin yet)
        self.lock = threading.Lock()

    # the arrays FrontEndView holds, as the rows so far
    cam_ts_ns = property(lambda self: self._cam_ns.view())
    cam_times = property(lambda self: self._cam.view())
    imu_times = property(lambda self: self._imu_t.view())
    _acc = property(lambda self: self._a.view())
    _gyro = property(lambda self: self._g.view())

    @property
    def imu_first(self):
        """The first frame the IMU reaches (FrontEndView's rule), once both streams have started."""
        if not self.has_imu:
            return 0
        assert len(self.imu_times) and len(self.cam_times), "imu_first before both streams started"
        return int(np.searchsorted(self.cam_times, self.imu_times[0]))

    def add_frame(self, t_ns, path):
        """One frame: its stamp [ns, camera clock] and its image file. Stamps must not decrease."""
        with self.lock:
            if self.t0_ns is None:
                self.W, self.H = target_resolution(path, self.pixel_limit)
                if self.calib.get("K") is not None:
                    from PIL import Image
                    with Image.open(path) as im:
                        w, h = self.calib.get("size") or im.size
                    K = np.array(self.calib["K"], float)
                    K[0] *= self.W / w
                    K[1] *= self.H / h
                    self.K = torch.from_numpy(K).float()
                self.t0_ns = int(t_ns)
                for s in self._pending:
                    self._add_imu(*s)
                self._pending = []
            assert not len(self.cam_ts_ns) or t_ns >= self.cam_ts_ns[-1], "frame stamps must not decrease"
            self.image_paths.append(path)
            self._cam_ns.append(int(t_ns))
            self._cam.append((int(t_ns) - self.t0_ns) * 1e-9)

    def add_imu(self, t_ns, acc, gyro):
        """One IMU sample: stamp [ns, IMU clock], accelerometer [m/s^2] and gyro [rad/s] in the IMU frame."""
        with self.lock:
            if self.t0_ns is None:
                self._pending.append((t_ns, acc, gyro))
            else:
                self._add_imu(t_ns, acc, gyro)

    def _add_imu(self, t_ns, acc, gyro):
        t = (int(t_ns) - self._shift - self.t0_ns) * 1e-9
        assert not self._imu_t.n or t > self.imu_times[-1], "IMU stamps must increase"
        self._imu_t.append(t)
        self._a.append(np.asarray(acc, float) @ self._R)
        self._g.append(np.asarray(gyro, float) @ self._R)

    def get_imu_segment(self, idx):
        """FrontEndView's, with no IMU sample appended meanwhile (its arrays read at one length)."""
        with self.lock:
            return super().get_imu_segment(idx)

    def imu_reaches(self, f):
        """Whether every IMU sample up to frame f's stamp has arrived (one sample past it has)."""
        return not self.has_imu or (self._imu_t.n > 0 and self.imu_times[-1] > self.cam_times[f])

    def __getitem__(self, i):
        """As FrontEndView: the frame at the processing size (Lanczos, [0, 1]) and K at that size."""
        return {"image": load_images([self.image_paths[i]], self.W, self.H)[0], "K": self.K}
