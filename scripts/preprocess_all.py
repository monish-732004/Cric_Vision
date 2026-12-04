"""Walk data/raw/clips/, run PreprocessingPipeline on each clip, save .npy features."""
from __future__ import annotations

import csv
import logging
import multiprocessing as mp
import sys
from pathlib import Path

# Ensure project root is on the path so `src` is importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CLIPS_DIR = Path("data/raw/clips")
PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
CLIP_TIMEOUT = 90  # seconds per clip before hard-killing the process

BATTING_LABELS = {"cover_drive", "pull_shot", "square_drive", "straight_drive", "sweep_shot"}
BOWLING_LABELS = {"bouncer", "yorker", "spin", "swing"}

MANIFEST_FIELDS = [
    "clip_path", "label", "action_type",
    "num_frames", "feature_shape", "status", "error_msg",
]


def label_to_action_type(label: str) -> str:
    if label in BATTING_LABELS:
        return "batting"
    if label in BOWLING_LABELS:
        return "bowling"
    return "unknown"


def _worker(video_path_str: str, label: str, action_type: str,
            out_dir_str: str, queue: mp.Queue) -> None:
    """Runs in a separate process — fully isolated, can be hard-killed."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import numpy as np
    try:
        from src.preprocessing.pipeline import PreprocessingPipeline
        pipeline = PreprocessingPipeline(config={"quality_threshold": 10.0})
        result = pipeline.run(video_path_str, action_type=action_type)
        feature_matrix = result["feature_matrix"]

        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{Path(video_path_str).stem}.npy"
        np.save(str(out_path), feature_matrix)

        queue.put({
            "status": "success",
            "num_frames": result["meta"]["total_frames"],
            "feature_shape": str(feature_matrix.shape),
            "error_msg": "",
        })
    except Exception as exc:
        queue.put({"status": "failed", "num_frames": "", "feature_shape": "", "error_msg": str(exc)})


def process_clip_safe(video_path: Path, label: str, action_type: str) -> dict:
    """Run clip processing in a subprocess with a hard timeout."""
    out_dir = PROCESSED_DIR / label
    queue: mp.Queue = mp.Queue()
    p = mp.Process(
        target=_worker,
        args=(str(video_path), label, action_type, str(out_dir), queue),
        daemon=True,
    )
    p.start()
    p.join(timeout=CLIP_TIMEOUT)

    if p.is_alive():
        p.terminate()
        p.join()
        return {
            "clip_path": str(video_path), "label": label, "action_type": action_type,
            "num_frames": "", "feature_shape": "", "status": "failed",
            "error_msg": f"timeout after {CLIP_TIMEOUT}s",
        }

    try:
        res = queue.get_nowait()
    except Exception:
        return {
            "clip_path": str(video_path), "label": label, "action_type": action_type,
            "num_frames": "", "feature_shape": "", "status": "failed",
            "error_msg": "worker exited with no result",
        }

    return {
        "clip_path": str(video_path), "label": label, "action_type": action_type,
        "num_frames": res["num_frames"], "feature_shape": res["feature_shape"],
        "status": res["status"], "error_msg": res["error_msg"],
    }


def main() -> None:
    if not CLIPS_DIR.exists():
        logger.error("Clips directory not found: %s", CLIPS_DIR)
        sys.exit(1)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    counts: dict[str, int] = {}
    total_ok = 0
    total_fail = 0

    label_dirs = sorted(d for d in CLIPS_DIR.iterdir() if d.is_dir())
    if not label_dirs:
        logger.warning("No label subdirectories found in %s", CLIPS_DIR)

    for label_dir in label_dirs:
        label = label_dir.name
        action_type = label_to_action_type(label)
        mp4_files = sorted(label_dir.glob("*.mp4"))

        if not mp4_files:
            logger.info("No .mp4 files in %s, skipping.", label_dir)
            continue

        counts[label] = 0
        for video_path in mp4_files:
            logger.info("Processing %s", video_path)
            row = process_clip_safe(video_path, label, action_type)
            manifest_rows.append(row)
            if row["status"] == "success":
                total_ok += 1
                counts[label] = counts.get(label, 0) + 1
                logger.info("OK  %s  shape=%s", video_path.name, row["feature_shape"])
            else:
                total_fail += 1
                logger.error("FAIL %s: %s", video_path.name, row["error_msg"])

    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    logger.info("Manifest saved to %s", MANIFEST_PATH)

    print(f"\n{'='*50}")
    print(f"✓ Total processed: {total_ok}")
    print(f"✗ Total failed:    {total_fail}")
    print("\nPer-label counts:")
    for lbl, cnt in sorted(counts.items()):
        warn = " ⚠ < 30 clips" if cnt < 30 else ""
        print(f"  {lbl}: {cnt}{warn}")
    print("="*50)


if __name__ == "__main__":
    mp.freeze_support()  # required on Windows for multiprocessing
    main()
