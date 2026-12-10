"""Xtream on one sequence: its frames and IMU fed to the streaming loop (`xtream.live.Stream`) in stamp order, and
the run's outputs.

`Stream` runs the front end window by window (SALAD retrieval, the DA3 window pass, the monocular metric prior,
covisibility edges, loops) and the back end in its own thread; see `xtream/live/stream.py`. Map inputs: each map
frame (`map.hz` grid) keeps the depth of the first window holding it, for the base map, and the back end keeps its
live poses, for the conditioned map passes (`reconstruction`).
"""

import os
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from xtream.io import run_dir, save_tum, write_run
from xtream.live.stream import Stream
from xtream.paths import data_dir


def map_step(stamps_ns, hz):
    """Map frames are every k-th frame: k from the median frame period, at about `hz`."""
    return max(1, int(round(1e9 / (hz * np.median(np.diff(np.asarray(stamps_ns, np.int64)))))))


def map_grid(stamps_ns, hz):
    """The map frames of a sequence (`map_step`)."""
    return list(range(0, len(stamps_ns), map_step(stamps_ns, hz)))


def run(seq, cfg, out_root=None):
    """Run Xtream on `seq` (a `Sequence`) with `cfg` (configs/mono*.yaml). Returns the run directory."""
    import dataclasses

    import torch

    seq0 = seq
    if any(seq.distortion) and cfg["calibrated"]:
        from xtream.data.undistort import undistorted
        seq = dataclasses.replace(seq, image_paths=undistorted(
            seq, os.path.join(data_dir(seq.dataset, "undistorted"), seq.name)))
    d = run_dir(seq.dataset, cfg["mode"], seq.name, out_root)
    mdir = os.path.join(d, "map_inputs")
    os.makedirs(mdir, exist_ok=True)
    writer, writes = ThreadPoolExecutor(1), []

    def save_map_inputs(j, inputs):
        writes.append(writer.submit(np.savez, os.path.join(mdir, f"w{j:05d}.npz"), **inputs))

    imu = len(seq.imu_ns) > 0
    calib = {"K": seq.K, "size": seq.size}
    if imu:
        calib.update(T_cam_imu=seq.T_cam_imu, timeshift_ns=seq.timeshift_ns, noise=seq.noise, gravity=seq.gravity)
    st = Stream(cfg, calib, on_map=save_map_inputs, map_every=map_step(seq.stamps_ns, cfg["map"]["hz"]))
    # every input in stamp order, on the camera clock (the IMU moved by its calibrated shift)
    ev = [(int(t), 0, i) for i, t in enumerate(seq.stamps_ns)]
    if imu:
        ev += [(int(t) - int(seq.timeshift_ns), -1, i) for i, t in enumerate(seq.imu_ns)]
    for _, kind, i in sorted(ev):
        if kind == 0:
            st.add_frame(int(seq.stamps_ns[i]), seq.image_paths[i])
        else:
            st.add_imu(int(seq.imu_ns[i]), seq.acc[i], seq.gyro[i])
    poses = st.finish()
    for w in writes:
        w.result()
    B, W = st.B, st.W
    with open(os.path.join(d, "backend_inputs.pkl"), "wb") as f:
        pickle.dump(dict(B.rec, metre_prior=dict(B.G.metre_prior), K_win=st.K_win), f)
    save_tum(os.path.join(d, "est.txt"), seq.stamps_ns, np.stack(poses))
    # map inputs: the final per-window log metres, the live poses after each window
    np.save(os.path.join(mdir, "log_metres.npy"), B.G.log_metres())
    back = cfg["map"]["snapshot_back"]
    Ps = np.zeros((len(W), back, 4, 4))
    for k in range(len(W)):
        lo, Pk = B.snaps[k]
        Ps[k, :len(Pk)] = Pk
    np.savez_compressed(os.path.join(mdir, "live_poses.npz"), lo=np.array([B.snaps[k][0] for k in range(len(W))]),
                        win=np.array(W), P=Ps)
    rec, wall = st.rec, st.wall
    med = lambda x: float(np.median(x)) if x else 0.0
    write_run(d, seq0, cfg["mode"], wall,
              config=dict(cfg, cropped=st.crop, images="undistorted" if seq is not seq0 else "as loaded"),
              extra={"peak_gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                     "realtime_factor": wall / ((seq.stamps_ns[-1] - seq.stamps_ns[0]) / 1e9),
                     "front_s": st.t_front, "backend_drain_s": st.t_back - st.t_front, "finish_s": wall - st.t_back,
                     "win_s_median": med(rec["t_win"]), "salad_s_median": med(rec["t_detect"]),
                     "da3_window_s_median": med(rec["t_window"]), "da3_edges_s_median": med(rec["t_edges"]),
                     "da3_loop_s_median": med(rec["t_loops"]), "metric_s_median": med(rec["t_metric"]),
                     "n_metric_priors": len(B.G.metre_prior), "n_windows": len(W), "n_edges": st.n_edges,
                     "n_loops": len(rec["t_loops"]), "n_loops_rejected": len(B.G.lc_rejected),
                     "init_guard_fired": B.guard_fired})
    print(f"xtream {cfg['mode']} {seq.dataset}/{seq.name}: {len(poses) / wall:.1f} fps, {st.n_edges} edges, "
          f"{len(rec['t_loops'])} loops -> {d}", flush=True)
    return d
