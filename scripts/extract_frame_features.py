"""Cache one EfficientNet-B0 feature vector per frame for every clip in the v2 manifest.

Frame sampling matches preprocess_cricshot10k_v2.py: every frame in order, first 90 only.
Output: data/processed/frame_features_effb0/<label>/<clip>.npy, float16 (n_frames, 1280).
Finished clips are skipped, so an interrupted run can simply be restarted.

Usage:
    python scripts/extract_frame_features.py
    python scripts/extract_frame_features.py --limit 20
    python scripts/extract_frame_features.py --flip    # mirrored frames, frame_features_effb0_flip/
    python scripts/extract_frame_features.py --crop    # batter crop, frame_features_effb0_crop/
    python scripts/extract_frame_features.py --crop --flip    # frame_features_effb0_crop_flip/
    python scripts/extract_frame_features.py --centre-crop [--flip]    # frame_features_effb0_centre[_flip]/
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST = BASE_DIR / "data" / "processed" / "cricshot10k_v2_manifest.csv"
OUT_DIR = BASE_DIR / "data" / "processed" / "frame_features_effb0"
LOG_PATH = BASE_DIR / "data" / "processed" / "frame_features_effb0_log.csv"
FLIP_OUT_DIR = BASE_DIR / "data" / "processed" / "frame_features_effb0_flip"
FLIP_LOG_PATH = BASE_DIR / "data" / "processed" / "frame_features_effb0_flip_log.csv"
BOXES_PATH = BASE_DIR / "data" / "processed" / "cricshot10k_crop_boxes.csv"
MAX_FRAMES = 90
SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LOG_FIELDS = ["clip_path", "label", "n_frames", "pose_frames", "status", "error"]


def load_boxes() -> dict[str, tuple[int, int, int]]:
    """clip_path -> (x0, y0, side) for clips with a usable box; others use the full frame."""
    with open(BOXES_PATH, newline="", encoding="utf-8") as f:
        return {r["clip_path"]: (int(r["x0"]), int(r["y0"]), int(r["side"]))
                for r in csv.DictReader(f) if r["status"] == "ok"}


def read_frames(path: Path, flip: bool = False,
                box: tuple[int, int, int] | str | None = None) -> np.ndarray:
    """box: (x0, y0, side) pixel crop, "centre" for a centred square, or None for the full frame."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if box == "centre":
            h, w = frame.shape[:2]
            side = min(h, w)              # 540 for the 896x540 clips
            frame = frame[(h - side) // 2:(h - side) // 2 + side, (w - side) // 2:(w - side) // 2 + side]
        elif box is not None:
            x0, y0, side = box
            frame = frame[y0:y0 + side, x0:x0 + side]
        frame = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        frames.append(frame[:, ::-1].copy() if flip else frame)
    cap.release()
    if not frames:
        raise RuntimeError("no frames could be read")
    return np.stack(frames)


@torch.inference_mode()
def extract(model: torch.nn.Module, frames: np.ndarray, batch_size: int) -> np.ndarray:
    out = []
    for i in range(0, len(frames), batch_size):
        x = torch.from_numpy(frames[i:i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
        out.append(model((x - MEAN) / STD).numpy())
    feats = np.concatenate(out).astype(np.float16)
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite features")
    return feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="Stop after this many newly extracted clips")
    ap.add_argument("--flip", action="store_true",
                    help="Mirror frames horizontally and write to frame_features_effb0_flip/")
    ap.add_argument("--crop", action="store_true",
                    help="Crop to the per-clip box from extract_crop_boxes.py before resizing")
    ap.add_argument("--centre-crop", action="store_true",
                    help="Crop a centred square (side = frame height) before resizing; no pose box")
    args = ap.parse_args()
    if args.crop and args.centre_crop:
        ap.error("--crop and --centre-crop are alternatives")
    out_dir = FLIP_OUT_DIR if args.flip else OUT_DIR
    log_path = FLIP_LOG_PATH if args.flip else LOG_PATH
    log_fields = LOG_FIELDS
    boxes = {}
    if args.crop:
        name = "frame_features_effb0_crop_flip" if args.flip else "frame_features_effb0_crop"
        out_dir = BASE_DIR / "data" / "processed" / name
        log_path = BASE_DIR / "data" / "processed" / f"{name}_log.csv"
        log_fields = LOG_FIELDS + ["cropped"]
        boxes = load_boxes()
    if args.centre_crop:
        name = "frame_features_effb0_centre_flip" if args.flip else "frame_features_effb0_centre"
        out_dir = BASE_DIR / "data" / "processed" / name
        log_path = BASE_DIR / "data" / "processed" / f"{name}_log.csv"

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        clips = [r for r in csv.DictReader(f) if r.get("status") == "ok"]

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()
    model.eval()

    new_log = not log_path.exists()
    done = skipped = failed = frames_total = 0
    t0 = time.time()
    with open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.DictWriter(logf, fieldnames=log_fields)
        if new_log:
            log.writeheader()
        for i, row in enumerate(clips, 1):
            clip = Path(row["clip_path"])
            out = out_dir / row["label"] / f"{clip.stem}.npy"
            if out.exists():
                skipped += 1
                continue
            if args.limit is not None and done + failed >= args.limit:
                break
            entry = {"clip_path": str(clip), "label": row["label"],
                     "n_frames": 0, "pose_frames": row.get("num_frames", ""), "status": "ok", "error": ""}
            box = "centre" if args.centre_crop else boxes.get(row["clip_path"])
            if args.crop:
                entry["cropped"] = box is not None
            try:
                feats = extract(model, read_frames(clip, flip=args.flip, box=box), args.batch_size)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.stem + ".tmp.npy")
                np.save(tmp, feats)
                os.replace(tmp, out)
                entry["n_frames"] = len(feats)
                frames_total += len(feats)
                done += 1
            except Exception as e:
                entry.update(status="failed", error=str(e)[:200])
                failed += 1
                print(f"FAILED {clip.name}: {e}", flush=True)
            log.writerow(entry)
            logf.flush()
            if (done + failed) % 100 == 0:
                elapsed = time.time() - t0
                left = (len(clips) - i) * elapsed / (done + failed) / 60
                print(f"[{i}/{len(clips)}] new={done} skipped={skipped} failed={failed} "
                      f"{frames_total / elapsed:.0f} frames/s, about {left:.0f} min left", flush=True)

    elapsed = time.time() - t0
    print(f"Finished: new={done} skipped={skipped} failed={failed} frames={frames_total} "
          f"in {elapsed / 60:.1f} min ({frames_total / max(elapsed, 1e-6):.0f} frames/s)")


if __name__ == "__main__":
    main()
