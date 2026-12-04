"""Bowl Release Challenge dataset loader.

Reads the data_split.csv and JSON annotation files from
data/archive (3)/ to produce structured summaries for bowling
analysis and coaching features.
"""
from __future__ import annotations
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "archive (3)"


# ── CSV helpers ──────────────────────────────────────────────────────────────

def load_split_csv(root: Optional[Path] = None) -> pd.DataFrame:
    """Load data_split.csv as a DataFrame."""
    root = root or _DEFAULT_ROOT
    csv_path = root / "data_split.csv"
    return pd.read_csv(csv_path)


def split_summary(root: Optional[Path] = None) -> dict:
    """High-level summary derived from data_split.csv."""
    df = load_split_csv(root)
    total_releases = int(df["number_bowl_release_events"].sum())
    by_set = df.groupby("set_name")["number_bowl_release_events"].agg(["count", "sum"]).to_dict()
    camera_angles = df["camera_angle"].value_counts().to_dict()
    return {
        "total_videos": len(df),
        "total_bowl_releases": total_releases,
        "by_set": {
            k: {"videos": int(v["count"]), "releases": int(v["sum"])}
            for k, v in zip(by_set["count"].keys(),
                            zip(by_set["count"].values(), by_set["sum"].values()))
        },
        "camera_angles": {k: int(v) for k, v in camera_angles.items()},
    }


# ── JSON annotation helpers ──────────────────────────────────────────────────

@lru_cache(maxsize=32)
def _load_annotation(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_bowl_releases(json_path: Path) -> list[dict]:
    """
    Extract all bowl release events from one annotation file.

    Returns a list of dicts with keys:
        frame_idx, bowling_type, bowler_hand, bowling_from, box
    """
    data = _load_annotation(str(json_path))
    events = data.get("event", {})
    releases = []
    for frame_idx, frame_events in events.items():
        for ev in frame_events:
            if ev.get("event") == "bowl release":
                releases.append({
                    "frame_idx":   int(frame_idx),
                    "bowling_type": ev.get("bowling_type", "unknown"),
                    "bowler_hand":  ev.get("bowler_hand",  "unknown"),
                    "bowling_from": ev.get("bowling_from", "unknown"),
                    "box":          ev.get("box", []),
                })
    return sorted(releases, key=lambda x: x["frame_idx"])


def aggregate_bowling_stats(root: Optional[Path] = None) -> dict:
    """
    Aggregate bowling stats across all annotated training + test videos.

    Returns bowling_type distribution, bowler_hand distribution,
    bowling_from distribution, and per-video release counts.
    """
    root = root or _DEFAULT_ROOT
    ann_dir = root / "data"
    if not ann_dir.exists():
        return {}

    bowling_type: dict[str, int] = {}
    bowler_hand:  dict[str, int] = {}
    bowling_from: dict[str, int] = {}
    per_video:    dict[str, int] = {}

    for json_file in sorted(ann_dir.glob("*.json")):
        try:
            releases = parse_bowl_releases(json_file)
        except Exception as exc:
            logger.warning("Skipping %s: %s", json_file.name, exc)
            continue
        video_name = json_file.stem
        per_video[video_name] = len(releases)
        for r in releases:
            bowling_type[r["bowling_type"]] = bowling_type.get(r["bowling_type"], 0) + 1
            bowler_hand[r["bowler_hand"]]   = bowler_hand.get(r["bowler_hand"],   0) + 1
            bowling_from[r["bowling_from"]] = bowling_from.get(r["bowling_from"], 0) + 1

    total = sum(per_video.values())
    return {
        "total_releases": total,
        "bowling_type":   bowling_type,
        "bowler_hand":    bowler_hand,
        "bowling_from":   bowling_from,
        "per_video":      per_video,
    }


def get_video_annotation(video_name: str, root: Optional[Path] = None) -> list[dict]:
    """Return bowl release events for a specific video by name."""
    root = root or _DEFAULT_ROOT
    json_path = root / "data" / f"{video_name}.json"
    if not json_path.exists():
        return []
    return parse_bowl_releases(json_path)


def list_videos(root: Optional[Path] = None) -> pd.DataFrame:
    """
    Return a DataFrame merging CSV split info with annotation availability.
    Columns: video_name, camera_angle, number_bowl_release_events, set_name, has_annotation
    """
    root = root or _DEFAULT_ROOT
    df = load_split_csv(root)
    ann_dir = root / "data"
    annotated = {p.stem for p in ann_dir.glob("*.json")} if ann_dir.exists() else set()
    df["has_annotation"] = df["video_name"].isin(annotated)
    return df
