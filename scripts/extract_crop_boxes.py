"""Compute one square batter crop box per clip by re-running MediaPipe Pose.

The .npy pose features don't keep raw landmarks, so they have to be detected again.
Frame sampling and the pose model match preprocess_cricshot10k_v2.py.

Box: union of visible landmarks over the clip, 15% padding per side, made square, clamped.
If a clip has no usable landmarks, status is "no_pose" and later steps use the full frame.
MediaPipe returns one person per frame, and nothing checks that this person is the batter.

Output: data/processed/cricshot10k_crop_boxes.csv (appended, so a restart resumes).

Usage:
    py -3 scripts/extract_crop_boxes.py --workers 8
    py -3 scripts/extract_crop_boxes.py --workers 8 --limit 100 --out <scratch.csv>
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST = BASE_DIR / "data" / "processed" / "cricshot10k_v2_manifest.csv"
OUT_PATH = BASE_DIR / "data" / "processed" / "cricshot10k_crop_boxes.csv"
POSE_MODEL = BASE_DIR / "pose_landmarker_lite.task"
MAX_FRAMES = 90
PAD = 0.15
MIN_VISIBILITY = 0.5
FIELDS = ["clip_path", "label", "width", "height", "n_frames", "n_detected",
          "x0", "y0", "side", "area_frac", "status", "error"]

_landmarker = None
_image = None
_format = None


def square_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[int, int, int]:
    """Pad a pixel box, make it square and keep it inside the frame. Returns (x0, y0, side)."""
    bw, bh = x1 - x0, y1 - y0
    side = max(bw * (1 + 2 * PAD), bh * (1 + 2 * PAD))
    side = int(round(min(side, w, h)))
    side = max(side, 1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(np.clip(cx - side / 2, 0, w - side)))
    top = int(round(np.clip(cy - side / 2, 0, h - side)))
    return left, top, side


def _init_worker() -> None:
    global _landmarker, _image, _format
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    _image, _format = mp.Image, mp.ImageFormat
    _landmarker = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    ))


def process(row: dict) -> dict:
    entry = {"clip_path": row["clip_path"], "label": row["label"], "width": 0, "height": 0,
             "n_frames": 0, "n_detected": 0, "x0": "", "y0": "", "side": "",
             "area_frac": "", "status": "ok", "error": ""}
    try:
        cap = cv2.VideoCapture(row["clip_path"])
        w, h = int(cap.get(3)), int(cap.get(4))
        entry.update(width=w, height=h)
        x0 = y0 = float("inf")
        x1 = y1 = float("-inf")
        while entry["n_frames"] < MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            entry["n_frames"] += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = _landmarker.detect(_image(image_format=_format.SRGB, data=rgb))
            if not res.pose_landmarks:
                continue
            pts = [(lm.x * w, lm.y * h) for lm in res.pose_landmarks[0]
                   if (lm.visibility or 0) >= MIN_VISIBILITY]
            if not pts:
                continue
            entry["n_detected"] += 1
            xs, ys = zip(*pts)
            x0, x1 = min(x0, min(xs)), max(x1, max(xs))
            y0, y1 = min(y0, min(ys)), max(y1, max(ys))
        cap.release()
        if entry["n_frames"] == 0:
            raise RuntimeError("no frames could be read")
        # Landmarks can be predicted off-frame, so clip the union before sizing the box.
        x0, x1 = max(x0, 0.0), min(x1, float(w))
        y0, y1 = max(y0, 0.0), min(y1, float(h))
        if entry["n_detected"] == 0 or x1 <= x0 or y1 <= y0:
            entry["status"] = "no_pose"
        else:
            left, top, side = square_box(x0, y0, x1, y1, w, h)
            entry.update(x0=left, y0=top, side=side, area_frac=round(side * side / (w * h), 4))
    except Exception as e:
        entry.update(status="failed", error=str(e)[:200])
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="Random sample of clips, for timing")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        clips = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    total = len(clips)
    if args.limit:
        random.seed(42)
        clips = random.sample(clips, args.limit)

    out = Path(args.out)
    done = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            done = {r["clip_path"] for r in csv.DictReader(f) if r.get("status") in {"ok", "no_pose", "failed"}}
    todo = [r for r in clips if r["clip_path"] not in done]
    print(f"clips {len(clips)}, already done {len(done)}, to process {len(todo)}", flush=True)

    t0 = time.time()
    frames = n = 0
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as logf, \
            Pool(args.workers, initializer=_init_worker) as pool:
        log = csv.DictWriter(logf, fieldnames=FIELDS)
        if new:
            log.writeheader()
        for entry in pool.imap_unordered(process, todo, chunksize=4):
            log.writerow(entry)
            logf.flush()
            n += 1
            frames += entry["n_frames"]
            if n % 200 == 0:
                rate = frames / (time.time() - t0)
                print(f"[{n}/{len(todo)}] {rate:.0f} frames/s", flush=True)
    elapsed = time.time() - t0
    per_clip = elapsed / max(n, 1)
    print(f"Finished {n} clips, {frames} frames in {elapsed / 60:.1f} min "
          f"({frames / max(elapsed, 1e-6):.0f} frames/s, {per_clip:.2f} s/clip); "
          f"all {total} clips would take about {per_clip * total / 3600:.2f} h")


if __name__ == "__main__":
    main()
