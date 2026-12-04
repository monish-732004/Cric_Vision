"""
Offline script: extract and save normalized pose landmarks from Bowl Release
Challenge bowling videos as .npy files for use as pro references in Coaching Studio.

Usage:
    python scripts/extract_pro_poses.py

Outputs one file per video to data/pro_poses/bowling/<video_stem>.npy
Each file is shape (N, 33, 3) — body-normalized landmark coordinates.
"""
import pathlib
import sys

# Make src importable when run from repo root
_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import numpy as np

from src.coaching.video_ingestor          import VideoIngestor
from src.coaching.pose_extractor          import PoseExtractor
from src.preprocessing.pose_preprocessor import PosePreprocessor

SOURCE_DIR = _ROOT / "data" / "archive (3)" / "videos"
OUT_DIR    = _ROOT / "data" / "pro_poses" / "bowling"

OUT_DIR.mkdir(parents=True, exist_ok=True)

ingestor     = VideoIngestor(target_fps=30, max_frames=300)
extractor    = PoseExtractor(min_detection_confidence=0.6, min_tracking_confidence=0.5)
preprocessor = PosePreprocessor()

video_files = sorted(SOURCE_DIR.glob("*.mp4"))
if not video_files:
    print(f"No .mp4 files found in {SOURCE_DIR}")
    sys.exit(1)

print(f"Found {len(video_files)} videos in {SOURCE_DIR}")
print(f"Saving to {OUT_DIR}\n")

ok = 0
skipped = 0

for video_file in video_files:
    out_path = OUT_DIR / (video_file.stem + ".npy")
    if out_path.exists():
        print(f"  SKIP (already exists): {video_file.name}")
        ok += 1
        continue

    print(f"Processing {video_file.name} ...", end=" ", flush=True)
    try:
        video_bytes = video_file.read_bytes()
        ingest_result = ingestor.ingest(video_bytes, label="pro")
        frames = ingest_result["frames"]

        pose_result = extractor.extract(frames)
        cleaned     = preprocessor.clean(pose_result["landmarks"], pose_result["visibility_mask"])
        normalized  = preprocessor.normalize_to_body(cleaned)   # (N, 33, 3)

        np.save(str(out_path), normalized)
        print(f"saved {normalized.shape} → {out_path.name}")
        ok += 1
    except Exception as exc:
        print(f"FAILED: {exc}")
        skipped += 1

print(f"\nDone: {ok} saved, {skipped} failed.")
