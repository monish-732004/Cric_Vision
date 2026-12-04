"""Compare MediaPipe pose models (lite / full / heavy) on a folder of clips.

For each model and clip it runs coaching.pose.extract_raw (raw landmarks are cached per model) and
reports:
    ms_per_frame     pose + background tracking time per frame (first run only; cached runs are skipped)
    detected         share of frames with a pose
    visibility       mean visibility of the 13 key joints, over detected frames
    jitter           median frame-to-frame acceleration of the key joints in raw (unsmoothed) landmarks,
                     in torso lengths per frame^2. Real movement contributes too, but it is the same for
                     every model, so lower = steadier tracking on the same clips.

Usage:
    py -3 scripts/compare_pose_models.py CLIP_FOLDER [--models lite full heavy] [--limit 20] [--out results.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from coaching.guard import KEY_JOINTS  # noqa: E402
from coaching.pose import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, extract_raw  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".m4v", ".mkv"}


def clip_stats(raw: np.ndarray, meta: dict) -> dict:
    w, h = meta["width"], meta["height"]
    xy = np.stack([raw[..., 0] * w, raw[..., 1] * h], axis=-1)
    det = np.isfinite(raw[:, 0, 0])
    torso = np.linalg.norm((xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2 - (xy[:, L_HIP] + xy[:, R_HIP]) / 2, axis=1)
    scale = np.nanmedian(torso) if det.any() else np.nan
    k = xy[:, KEY_JOINTS]
    acc = np.linalg.norm(k[2:] - 2 * k[1:-1] + k[:-2], axis=-1) / scale
    return {
        "frames": len(raw),
        "ms_per_frame": 1000 * meta.get("seconds_per_frame", np.nan),
        "detected": det.mean(),
        "visibility": float(np.nanmean(raw[det][:, KEY_JOINTS, 3])) if det.any() else np.nan,
        "jitter": float(np.nanmedian(acc)) if np.isfinite(acc).any() else np.nan,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--models", nargs="+", default=["lite", "full", "heavy"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="Optional CSV of per-clip results")
    args = ap.parse_args()

    clips = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in VIDEO_EXT)[:args.limit]
    if not clips:
        raise SystemExit(f"no video files found in {args.folder}")
    rows = []
    for model in args.models:
        for c in clips:
            raw, meta = extract_raw(c, model)
            rows.append({"model": model, "clip": c.name, **clip_stats(raw, meta)})
        print(f"{model}: {len(clips)} clips done", flush=True)
    df = pd.DataFrame(rows)
    if args.out:
        df.to_csv(args.out, index=False)
    summary = df.groupby("model", sort=False).agg(
        clips=("clip", "count"), ms_per_frame=("ms_per_frame", "mean"), detected=("detected", "mean"),
        visibility=("visibility", "mean"), jitter=("jitter", "median"))
    print(f"\n{len(clips)} clips from {args.folder}")
    print(summary.round({"ms_per_frame": 1, "detected": 3, "visibility": 3, "jitter": 4}).to_string())
    print("\nms_per_frame includes background tracking and is only measured when a clip is first extracted with "
          "that model (cached results keep their original timing).")


if __name__ == "__main__":
    main()
