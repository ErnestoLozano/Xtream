"""Calibration for `xtream.live.Stream` (mono-inertial): Kalibr's output files, or the native YAML.

Native YAML (flat keys): K (3x3), distortion, T_cam_imu (4x4, IMU -> camera, OpenCV axes),
timeshift_ns (t_imu = t_cam + timeshift), noise {acc_density, gyro_density, acc_walk, gyro_walk}, gravity.
Kalibr: camchain-imucam.yaml (cam0: intrinsics, distortion_coeffs, T_cam_imu, timeshift_cam_imu [s]) and
imu.yaml (accelerometer/gyroscope noise density and random walk, under imu0: or flat); the same conventions.
"""

import numpy as np
import yaml


def load_calib(path, imu_path=""):
    c = yaml.safe_load(open(path))
    if "cam0" not in c:
        assert not imu_path, "imu_path is for Kalibr's camchain-imucam.yaml"
        return c
    cam = c["cam0"]
    assert cam.get("camera_model", "pinhole") == "pinhole", cam.get("camera_model")
    fu, fv, pu, pv = cam["intrinsics"]
    out = {"K": [[fu, 0.0, pu], [0.0, fv, pv], [0.0, 0.0, 1.0]],
           "distortion": [float(x) for x in cam.get("distortion_coeffs", [])],
           "T_cam_imu": np.asarray(cam["T_cam_imu"], float).tolist(),
           "timeshift_ns": int(round(float(cam.get("timeshift_cam_imu", 0.0)) * 1e9)), "gravity": 9.81}
    assert imu_path, "Kalibr: imu.yaml (noise) as imu_path"
    imu = yaml.safe_load(open(imu_path))
    imu = imu.get("imu0", imu)          # Kalibr's output (imu0: ...) or its input file (flat keys)
    out["noise"] = {"acc_density": float(imu["accelerometer_noise_density"]),
                    "gyro_density": float(imu["gyroscope_noise_density"]),
                    "acc_walk": float(imu["accelerometer_random_walk"]),
                    "gyro_walk": float(imu["gyroscope_random_walk"])}
    return out
