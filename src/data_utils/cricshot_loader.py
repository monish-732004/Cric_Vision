"""
CricShot10k dataset loader.
Dataset: 10,086 video clips, 15 batting shot classes (men's, women's, U-19).
Paper:   CricShot10k — IEEE Access 2026, DOI 10.1109/ACCESS.2026.3663220

The full video data lives on Google Drive (not included in this repo).
This loader works with whatever local subset is present and documents the schema.
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CRICSHOT_ROOT = Path("data/CricShot10k-main/CricShot10k-main")

SHOT_CLASSES = [
    "Cover Drive",
    "Defensive",
    "Down The Wicket",
    "Flick",
    "Hook",
    "Late Cut",
    "Lofted Legside",
    "Lofted Offside",
    "Pull",
    "Reverse Sweep",
    "Scoop",
    "Square Cut",
    "Straight Drive",
    "Sweep",
    "Upper Cut",
]

# Expected class counts from README
EXPECTED_COUNTS = {
    "Cover Drive": 793, "Defensive": 587, "Down The Wicket": 844,
    "Flick": 947, "Hook": 532, "Late Cut": 325,
    "Lofted Legside": 1094, "Lofted Offside": 1054, "Pull": 769,
    "Reverse Sweep": 257, "Scoop": 279, "Square Cut": 1000,
    "Straight Drive": 419, "Sweep": 905, "Upper Cut": 281,
}


def dataset_stats() -> dict:
    """Return metadata about CricShot10k."""
    return {
        "name": "CricShot10k",
        "total_clips": 10086,
        "num_classes": 15,
        "classes": SHOT_CLASSES,
        "expected_counts": EXPECTED_COUNTS,
        "frames_per_clip": 15,
        "input_size": 224,
        "best_model": "EfficientNetV2-S + GRU(128)",
        "best_accuracy": 0.89,
        "paper_doi": "10.1109/ACCESS.2026.3663220",
        "notes": (
            "Full video data available on Google Drive. "
            "Pipeline: YOLOv11 player detection → striker crop → "
            "segmentation mask → EfficientNetV2-S + GRU."
        ),
    }


def list_local_clips(data_root: Optional[str] = None) -> dict[str, list[Path]]:
    """
    Scan a local directory for CricShot10k-style class folders containing .mp4 / .avi clips.
    Returns {class_name: [video_path, ...]} for present classes.
    Expected structure:
        data_root/
            Cover Drive/
                vid1_1.mp4
                ...
            Defensive/
                ...
    """
    root = Path(data_root) if data_root else CRICSHOT_ROOT / "dataset"
    found: dict[str, list[Path]] = {}
    if not root.exists():
        logger.debug("CricShot10k video root not found: %s", root)
        return found
    for cls in SHOT_CLASSES:
        cls_dir = root / cls
        if cls_dir.is_dir():
            clips = sorted(cls_dir.glob("*.mp4")) + sorted(cls_dir.glob("*.avi"))
            if clips:
                found[cls] = clips
    return found


def get_class_label(idx: int) -> str:
    return SHOT_CLASSES[idx] if 0 <= idx < len(SHOT_CLASSES) else "Unknown"


def get_class_index(label: str) -> int:
    try:
        return SHOT_CLASSES.index(label)
    except ValueError:
        return -1
