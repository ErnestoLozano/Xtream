"""Xtream's window loop on a stream of frames and IMU samples (`xtream.pipeline.run` feeds a whole sequence to it).

A window starts as soon as its frames (and, mono-inertial, the IMU up to its last frame) have arrived:
  1. SALAD descriptors of its frames and their loop candidates (`frontend.loops`);
  2. one DA3 pass: its poses and depth; the depth ratio on the frame it shares with the previous window links the
     two windows' units (metres);
  3. monocular: the metric prior on its keyframes (`frontend.metric_prior`);
  4. covisibility edges to the windows 1-3 back with a SALAD keyframe match above `salad_sim`: one DA3 pass
     [end of j | keyframes i | keyframes j] each;
  5. loops (CLoSeR's streaming detection): one DA3 pass [end of j | frames of i | frames of j | end of j] each.
Every output goes to the back end (`backend.Backend`, its own thread) as it is produced; the front end never reads
it back. Each map frame (every `map_every`-th frame) is handed out with the depth of the first window holding it.
"""

import queue
import threading
import time

import numpy as np

from xtream.backend.backend import Backend, windows
from xtream.backend.sim3 import to_opencv
from xtream.frontend.da3 import Prefetch, camera_to_world, crop_to_aspect, load_da3
from xtream.frontend.loops import LoopCandidates, load_detector
from xtream.live.view import LiveView


def map_inputs(frames, s, pred, conf_pct, pix):
    """A window's map frames: their depth (every `pix`-th pixel, the window's unit), the mask of pixels above the
    window's `conf_pct` confidence percentile, and DA3's intrinsics of each."""
    conf = np.asarray(pred.conf)
    q = np.percentile(conf, conf_pct)
    return dict(frames=np.array(frames),
                depth=np.stack([np.asarray(pred.depth[f - s], np.float32)[::pix, ::pix] for f in frames]),
                keep=np.stack([conf[f - s][::pix, ::pix] >= q for f in frames]),
                K=np.stack([np.asarray(pred.intrinsics[f - s], np.float64) for f in frames]))


class Stream:
    """Xtream on a stream. `cfg`: a mode's configuration (configs/mono*.yaml). `calib`: see `LiveView`; monocular
    needs none ({}: uncalibrated, no IMU) and ignores a given one's IMU. Callbacks:
      on_update(kind, key, poses, log_metres): back-end thread, after every window ("win", k) or loop ("loop",
        (j, i)) the graph took; poses: every frame's current camera-to-world pose so far (OpenCV axes).
      on_map(j, inputs): front-end thread, the map frames window j holds first (`map_inputs`).
    `map_every`: map frames every k-th frame (default: from the first window's frame period, at cfg map.hz)."""

    def __init__(self, cfg, calib, on_update=None, on_map=None, map_every=None):
        self.cfg, self.mono = cfg, cfg["mode"] == "mono"
        self.view = LiveView(calib)
        assert self.mono or self.view.has_imu, "mono-inertial needs T_cam_imu"
        assert self.mono or not any(calib.get("distortion", ())), "mono-inertial: rectified images only"
        self.on_update, self.on_map, self.map_every = on_update, on_map, map_every
        self.WS, self.O, self.K = cfg["window"], cfg["overlap"], cfg["keyframes"]
        self.W, self.B, self.closed, self.err = [], None, False, []
        self.cv = threading.Condition()
        self.rec = {k: [] for k in ("t_win", "t_detect", "t_window", "t_edges", "t_loops", "t_metric")}
        self.K_win, self.n_edges, self.crop = {}, 0, False
        paths = self.view.image_paths           # grows with the stream; the detector and prefetch read it
        self.det = load_detector(paths, self.WS, cfg["loops"], cfg["loops"]["salad_sim"])
        self.da3 = load_da3(cfg["model"])
        self.metric = None
        if self.mono:
            from xtream.frontend.metric_prior import MetricPrior
            self.metric = MetricPrior(load_da3(cfg["metric_prior"]["model"]), cfg["metric_prior"])
        self.prefetch = Prefetch(self.da3, paths)
        self.cands = LoopCandidates(self.W, self.WS, self.O, cfg["loops"]["chord_arc"], cfg["loops"]["nms_windows"])
        self.front = threading.Thread(target=self._front, daemon=True)
        self.front.start()

    # ---------------------------------------------------------------- input
    def add_frame(self, t_ns, path):
        self.view.add_frame(t_ns, path)
        with self.cv:
            self.cv.notify()

    def add_imu(self, t_ns, acc, gyro):
        self.view.add_imu(t_ns, acc, gyro)
        with self.cv:
            self.cv.notify()

    def finish(self):
        """End of stream: the remaining frames as the last windows, the final solve; every frame's pose (camera to
        world, OpenCV axes)."""
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.front.join()
        assert not self.err, self.err[0]
        return self.poses

    # ---------------------------------------------------------------- scheduling
    def _next_window(self):
        """Block until window len(W) can start: (s, e), or None at the end of the stream."""
        j, S = len(self.W), self.WS - self.O
        with self.cv:
            while True:
                n = len(self.view)
                s = j * S
                if self.closed:
                    final = windows(n, self.WS, self.O)
                    assert final[:j] == self.W, "a live window differs from the whole sequence's"
                    return final[j] if j < len(final) else None
                if n >= s + self.WS and self.view.imu_reaches(s + self.WS - 1):
                    return s, s + self.WS
                self.cv.wait(0.5)

    def _set_windows(self):
        """The back end's window list: the live windows, plus the next one's start (window 0's init reads it)."""
        S = self.WS - self.O
        self.B.windows[:] = self.W + ([] if self.closed else [(self.W[-1][0] + S, self.W[-1][0] + S + self.WS)])

    def _keyframes(self, k):
        """The frames the graph keeps of window k's new frames (`ExplicitGraph._keep`)."""
        s, e = self.W[k]
        new = list(range(s if k == 0 else s + self.O, e))
        return sorted({new[i] for i in np.round(np.linspace(0, len(new) - 1,
                                                            max(min(self.K, len(new)), 2))).astype(int)})

    def _desc(self, frames):
        return self.det.descriptors[[self.det._frame_to_row[f] for f in frames]].numpy()

    # ---------------------------------------------------------------- back end
    def _start(self):
        """At window 0 (both streams started): the back end, the crop and the map spacing."""
        from PIL import Image
        cfg, bk = self.cfg, self.cfg["backend"]
        with Image.open(self.view.image_paths[0]) as im:
            W_img, H_img = im.size
        self.crop = bool(cfg["canon_aspect"] and W_img / H_img > cfg["crop_above"] + 1e-6)
        if self.crop:
            crop_to_aspect([self.da3] + ([self.metric.model] if self.metric else []), cfg["canon_aspect"])
        if self.map_every is None:              # the first window's frame period
            dt = float(np.median(np.diff(self.view.cam_ts_ns[: self.WS])))
            self.map_every = max(1, int(round(1e9 / (cfg["map"]["hz"] * dt))))
        self.B = Backend(self.view, self.WS, self.O, lm_steps=bk["lm_steps"], imu_scale=bk["imu_scale"],
                         reset_every=bk["reset_every"], keyframes=self.K, use_imu=not self.mono,
                         loop_gate_dof=bk["loop_gate_dof"], lc_check_t=bk["lc_check_t"],
                         lc_check_iters=bk["lc_check_iters"], snapshot_back=cfg["map"]["snapshot_back"])
        self.ops = queue.Queue()
        self.l0 = {}
        self.back = threading.Thread(target=self._backend, daemon=True)
        self.back.start()

    def _backend(self):
        try:
            while (op := self.ops.get()) is not None:
                if self.mono:
                    self.B.op(op, l_init=self.l0["v"])
                else:
                    self.B.op(op)
                if self.on_update is not None:
                    n = self.B.windows[self.B.last][1]
                    ps = self.B.G.poses(list(range(n)))
                    self.on_update(op[0], op[1], [to_opencv(ps[f].matrix()) for f in range(n)],
                                   [float(x) for x in self.B.G.log_metres()[: self.B.last + 1]])
        except Exception:
            import traceback
            self.err.append(traceback.format_exc())
            raise

    # ---------------------------------------------------------------- front end
    def _front(self):
        try:
            self._loop()
        except Exception:
            import traceback
            self.err.append(traceback.format_exc())
            if self.B is not None:
                self.ops.put(None)
            raise

    def _loop(self):
        import torch
        cfg, W, O, WS, det, da3 = self.cfg, self.W, self.O, self.WS, self.det, self.da3
        paths = self.view.image_paths
        mcfg, sim, owned, prev_z, last = cfg["map"], cfg["edges"]["salad_sim"], set(), None, None
        torch.cuda.reset_peak_memory_stats()
        while (win := self._next_window()) is not None:
            s, e = win
            j = len(W)
            if j == 0:
                self._start()
                self.t_start = last = time.perf_counter()
            W.append(win)
            self._set_windows()
            fr = list(range(s, e))
            t0 = time.perf_counter()
            det.extract_window_descriptors(fr, [paths[f] for f in fr])
            pend = det.detect_window_loops(fr)
            t1 = time.perf_counter()
            if len(self.view) >= e - O + WS:    # the next window's images already here: preprocess them meanwhile
                self.prefetch(range(e - O, e - O + WS))
            P, pred = camera_to_world(da3, paths, fr)
            z = np.asarray(pred.depth, np.float64)
            self.K_win[j] = np.asarray(pred.intrinsics, np.float32)     # DA3's own camera per frame, processed size
            ratio = None
            if prev_z is not None:
                assert prev_z.shape == z[0].shape, (prev_z.shape, z[0].shape)
                ok = np.isfinite(prev_z) & np.isfinite(z[0]) & (z[0] > 0)
                ratio = float(np.median(prev_z[ok] / z[0][ok]))
            prev_z = z[len(z) - O] if len(z) > O else None
            if self.metric is not None:
                tm = time.perf_counter()
                lm, prior = self.metric.window(j, paths, self._keyframes(j), s, z, pred, P, ratio)
                if j == 0:
                    self.l0["v"] = lm
                if prior is not None:
                    self.B.G.metre_prior[j] = prior
                torch.cuda.synchronize()
                self.rec["t_metric"].append(time.perf_counter() - tm)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            self.ops.put(("win", j, P, ratio))
            new_maps = [f for f in range(s, e) if f % self.map_every == 0 and f not in owned]
            if new_maps and self.on_map is not None:
                self.on_map(j, map_inputs(new_maps, s, pred, mcfg["conf_pct"], mcfg["pix"]))
            owned.update(new_maps)
            # covisibility edges
            sj = self._keyframes(j)
            for g in cfg["edges"]["gaps"]:
                i = j - g
                if i < 0:
                    continue
                si = self._keyframes(i)
                Sm = self._desc(sj) @ self._desc(si).T
                # frames shared through the windows' overlap are not covisibility
                m = [(sj[q_], si[p_]) for q_, p_ in zip(*np.where(Sm > sim)) if sj[q_] - si[p_] > O]
                if not m:
                    continue
                Pe, _ = camera_to_world(da3, paths, list(range(e - O, e)) + si + sj)
                self.n_edges += 1
                self.ops.put(("loop", (j, i), {"cam_poses": Pe.astype(np.float32), "selected_i_frames": si,
                                               "selected_j_frames": sj, "frame_matches": [[x, y] for x, y in m],
                                               "overlap_size": O}))
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            # loops
            for i in self.cands.add_window(j, P, pend):
                si, sjl, fm = self.cands.loop_frames(j, i)
                jend = list(range(e - O, e))
                tl = time.perf_counter()
                Pb, _ = camera_to_world(da3, paths, jend + si + sjl + jend)
                torch.cuda.synchronize()
                self.rec["t_loops"].append(time.perf_counter() - tl)
                self.ops.put(("loop", (j, i), {"cam_poses": Pb.astype(np.float32), "selected_i_frames": si,
                                               "selected_j_frames": sjl, "frame_matches": fm, "overlap_size": O}))
            now = time.perf_counter()
            self.rec["t_detect"].append(t1 - t0)
            self.rec["t_window"].append(t2 - t1)
            self.rec["t_edges"].append(t3 - t2)
            self.rec["t_win"].append(now - last)
            last = now
        assert self.B is not None, "the stream ended before one window"
        self._set_windows()
        self.t_front = time.perf_counter() - self.t_start
        self.ops.put(None)
        self.back.join()
        assert not self.err, self.err[0]
        self.t_back = time.perf_counter() - self.t_start
        self.B.close()
        self.wall = time.perf_counter() - self.t_start
        self.poses = [to_opencv(P) for P in self.B.poses()]
