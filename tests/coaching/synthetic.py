"""Synthetic side-on right-handed batter with known geometry, in MediaPipe's raw format.

Pixel layout (y up while building; converted to image y-down at the end), torso = 200 px:
    hips (500, 500), shoulders (500, 700), ears (500, 800), nose (520, 800) looking towards +x
    front (left) ankle travels 550 -> 710 px over frames 12-22  => stride 0.8 torso
    front knee fixed at (600, 300)
    wrists: stance 450, backlift top 750 at frame 20, accelerating downswing to 350 at frame 30
    front elbow 50 px (0.25 torso) above the wrists
    nose dips 20 px (0.10 torso) between frames 20 and 30
    last 10 frames are still  => finish balance 0
"""
from __future__ import annotations

import math

import numpy as np

from coaching.pose import Pose, clean

N, FPS, W, H, TORSO = 60, 30.0, 1000, 1000, 200.0
KNEE = np.array([600.0, 300.0])
HIP = np.array([500.0, 500.0])
ANKLE_LANDED = np.array([710.0, 100.0])


def build(n: int = N, stride: bool = True, mirror: bool = False, knee=KNEE) -> np.ndarray:
    P = np.zeros((n, 33, 2))
    for t in range(n):
        P[t, :] = HIP
        P[t, 23] = P[t, 24] = HIP
        P[t, 11] = P[t, 12] = (500, 700)
        P[t, 7] = P[t, 8] = (500, 800)
        dip = 20 * math.sin(math.pi * (t - 20) / 10) if 20 <= t <= 30 else 0.0
        P[t, 0] = (520, 800 - abs(dip))
        ax = 550 + (160 * np.clip((t - 12) / 10, 0, 1) if stride else 0)
        P[t, 27] = (ax, 100)
        P[t, 28] = (450, 100)
        P[t, 29] = P[t, 31] = P[t, 27]
        P[t, 30] = P[t, 32] = P[t, 28]
        P[t, 25] = knee
        P[t, 26] = (470, 300)
        if t < 10:
            wy = 450
        elif t < 20:
            wy = 450 + 300 * (t - 10) / 10
        elif t <= 30:
            s = (t - 20) / 10
            wy = 750 - 400 * s * s
        elif t < 50:
            wy = 350 + 250 * (t - 30) / 20
        else:
            wy = 600
        P[t, 15] = P[t, 16] = (560, wy)
        P[t, 13] = (540, wy + 50)
        P[t, 14] = (520, wy + 20)
    if mirror:
        P[..., 0] = W - P[..., 0]
    raw = np.zeros((n, 33, 4), dtype=np.float32)
    raw[..., 0] = P[..., 0] / W
    raw[..., 1] = (H - P[..., 1]) / H
    raw[..., 3] = 0.99
    return raw


def still_camera(n: int) -> list:
    return [None] + [{"zoom": 1.0, "dx": 0.0, "dy": 0.0} for _ in range(n - 1)]


def meta(n: int = N, motion: list | None = None) -> dict:
    return {"fps": FPS, "width": W, "height": H, "camera_motion": motion if motion is not None else still_camera(n)}


def pose_from(raw: np.ndarray, motion: list | None = None) -> Pose:
    return clean(raw, meta(len(raw), motion), "right")
