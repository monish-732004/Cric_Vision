"""JUCricket dataset loader — maps action categories to reference image paths."""
from __future__ import annotations
from pathlib import Path
from typing import Optional

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "JUCricket-main" / "JUCricket-main"

# Canonical action taxonomy from the JUCricket benchmark
JU_BATTING_ACTIONS = ["Cut", "Drive", "PullShot", "Sweep", "Scoop", "Straight", "Leg_Shot"]
JU_BOWLING_ACTIONS = ["fast_bowl", "spin_bowl"]
JU_FIELDING_ACTIONS = ["catching_a_ball", "run_out", "stumping", "diving_stop", "boundary_save"]
JU_UMPIRE_ACTIONS = ["Six", "Four", "Out", "Wide", "No_ball", "Leg_Bye"]

ACTION_ROLE_MAP: dict[str, str] = {
    **{a: "Batting" for a in JU_BATTING_ACTIONS},
    **{a: "Bowling" for a in JU_BOWLING_ACTIONS},
    **{a: "Fielding" for a in JU_FIELDING_ACTIONS},
    **{a: "Umpire"  for a in JU_UMPIRE_ACTIONS},
}

# Friendly display labels
DISPLAY_LABELS: dict[str, str] = {
    "Cut": "Cut Shot", "Drive": "Drive", "PullShot": "Pull Shot",
    "Sweep": "Sweep", "Scoop": "Scoop", "Straight": "Straight Drive",
    "Leg_Shot": "Leg Glance", "fast_bowl": "Fast Bowling",
    "spin_bowl": "Spin Bowling", "catching_a_ball": "Catch",
    "run_out": "Run Out", "stumping": "Stumping",
    "diving_stop": "Diving Stop", "boundary_save": "Boundary Save",
    "Six": "Six Signal", "Four": "Four Signal", "Out": "Out Signal",
    "Wide": "Wide Signal", "No_ball": "No Ball Signal", "Leg_Bye": "Leg Bye Signal",
}


def _find_sample_images(root: Path, role: str, action: str) -> list[Path]:
    """Return available sample images for a given role/action from the pictures folder."""
    pics_dir = root / "JU-Cricket_pictures" / role
    if not pics_dir.exists():
        return []
    # Match by action substring in filename (e.g. "ju_cr_Drive_28.jpg")
    return sorted(
        p for p in pics_dir.iterdir()
        if action.lower().replace("_", "") in p.stem.lower().replace("_", "")
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def get_reference_images(
    action_type: str,
    action_name: Optional[str] = None,
    root: Optional[Path] = None,
) -> dict[str, list[Path]]:
    """
    Return a mapping {action_display_label: [image_path, ...]} for the given role.

    Args:
        action_type: "batting", "bowling", "fielding", or "umpire"
        action_name: optional specific action to filter to
        root: override dataset root path
    """
    root = root or _DEFAULT_ROOT
    role_map = {
        "batting": ("Batting", JU_BATTING_ACTIONS),
        "bowling": ("Bowling", JU_BOWLING_ACTIONS),
        "fielding": ("Fielding", JU_FIELDING_ACTIONS),
        "umpire": ("Umpire", JU_UMPIRE_ACTIONS),
    }
    role_key = action_type.lower()
    if role_key not in role_map:
        return {}

    role_dir, actions = role_map[role_key]
    if action_name:
        actions = [a for a in actions if a.lower() == action_name.lower()]

    result: dict[str, list[Path]] = {}
    for action in actions:
        imgs = _find_sample_images(root, role_dir, action)
        label = DISPLAY_LABELS.get(action, action)
        result[label] = imgs
    return result


def get_taxonomy() -> dict[str, list[str]]:
    """Return the full JUCricket action taxonomy."""
    return {
        "Batting": [DISPLAY_LABELS[a] for a in JU_BATTING_ACTIONS],
        "Bowling": [DISPLAY_LABELS[a] for a in JU_BOWLING_ACTIONS],
        "Fielding": [DISPLAY_LABELS[a] for a in JU_FIELDING_ACTIONS],
        "Umpire":  [DISPLAY_LABELS[a] for a in JU_UMPIRE_ACTIONS],
    }


def dataset_stats(root: Optional[Path] = None) -> dict:
    """Return high-level stats about available sample images."""
    root = root or _DEFAULT_ROOT
    pics_dir = root / "JU-Cricket_pictures"
    if not pics_dir.exists():
        return {"available": False, "sample_images": 0, "roles": 0}

    total = sum(
        1 for p in pics_dir.rglob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    roles = [d.name for d in pics_dir.iterdir() if d.is_dir()]
    return {
        "available": True,
        "sample_images": total,
        "roles": len(roles),
        "total_dataset_images": 15728,
        "role_names": roles,
    }
