"""INTERNAL TESTING ONLY: check that RTMPose (rtmlib, Halpe-26 body + feet) installs and runs.

Runs RTMPose on one clip on the CPU, and MediaPipe (the current CoachMe model) on the same clip, then
prints speed, detection rate and the downloaded model sizes. This is not the pose comparison:
that waits for phone clips and hand labels (docs/pose_model_plan.md).

Licence note: some RTMPose training data is research-only. Commercial use must be checked before any
switch (docs/pose_model_plan.md).

    py -3 scripts/rtmpose_smoke_test.py [clip] [--mode balanced|lightweight|performance]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_CLIP = ROOT / "data/CricShot10k-main/CricShot10k-main/Defensive/Defensive/vid100_0.avi"

# Halpe-26 index -> name. CoachMe needs heels (24, 25) and big toes (20, 21).
HALPE26 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
           "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "head", "neck",
           "hip", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel"]
KEY_JOINTS = [0, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 24, 25]
THR = 0.3


def run_rtmpose(clip: Path, mode: str, det_every: int = 1) -> dict:
    """det_every > 1 runs the person detector only every N frames and tracks in between (rtmlib PoseTracker)."""
    from rtmlib import BodyWithFeet, PoseTracker
    t0 = time.perf_counter()
    model = PoseTracker(BodyWithFeet, det_frequency=det_every, mode=mode, backend="onnxruntime", device="cpu",
                        to_openpose=False, tracking=False)
    load_s = time.perf_counter() - t0
    cap = cv2.VideoCapture(str(clip))
    times, found, all_key, people, shapes = [], 0, 0, [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        kpts, scores = model(frame)
        times.append(time.perf_counter() - t)
        kpts, scores = np.asarray(kpts), np.asarray(scores)
        shapes = kpts.shape
        people.append(len(kpts))
        if len(kpts):
            best = int(np.argmax(scores.mean(axis=1)))
            found += 1
            all_key += bool((scores[best, KEY_JOINTS] > THR).all())
    n = len(times)
    return {"model": f"RTMPose BodyWithFeet ({mode}, detector every {det_every} frames)", "frames": n, "load_s": round(load_s, 1),
            "ms_per_frame": round(1000 * float(np.median(times[1:] or times)), 1),
            "pose_found_pct": round(100 * found / n, 1), "all_key_joints_pct": round(100 * all_key / n, 1),
            "mean_people_detected": round(float(np.mean(people)), 2), "keypoint_array_shape": list(shapes or [])}


def run_mediapipe(clip: Path, model: str = "lite") -> dict:
    """Same settings as coaching/pose.py, but nothing is saved (the landmark cache is left untouched)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    from coaching import pose_model_path
    opts = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(pose_model_path(model))),
                                 running_mode=RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.5,
                                 min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    times, found, all_key, i = [], 0, 0, 0
    mp_key = [0, 11, 12, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]   # same joints as KEY_JOINTS
    with PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            t = time.perf_counter()
            res = lm.detect_for_video(img, int(round(i * 1000 / fps)))
            times.append(time.perf_counter() - t)
            i += 1
            if res.pose_landmarks:
                found += 1
                vis = np.array([p.visibility for p in res.pose_landmarks[0]])
                all_key += bool((vis[mp_key] > 0.5).all())
    n = len(times)
    return {"model": f"MediaPipe {model}", "frames": n, "ms_per_frame": round(1000 * float(np.median(times)), 1),
            "pose_found_pct": round(100 * found / n, 1), "all_key_joints_pct": round(100 * all_key / n, 1)}


def model_files() -> list[dict]:
    hub = Path.home() / ".cache" / "rtmlib" / "hub" / "checkpoints"
    return [{"file": p.name, "mb": round(p.stat().st_size / 1e6, 1)} for p in sorted(hub.glob("*.onnx"))] \
        if hub.exists() else [{"note": f"no model cache found at {hub}"}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", nargs="?", type=Path, default=DEFAULT_CLIP)
    ap.add_argument("--mode", default="balanced", choices=["balanced", "lightweight", "performance"])
    ap.add_argument("--det-every", type=int, default=1, help="run the person detector every N frames")
    args = ap.parse_args()
    out = {"clip": str(args.clip.relative_to(ROOT) if args.clip.is_relative_to(ROOT) else args.clip),
           "results": [run_rtmpose(args.clip, args.mode, args.det_every), run_mediapipe(args.clip)],
           "model_files": model_files()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
