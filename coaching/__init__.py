"""CricVision MVP coaching engine (command-line prototype).

Modules:
    shot_classifier  predict_shot() on the frozen centre_crop classifier
    pose             MediaPipe Pose, raw landmark saving, cleaning, body normalisation
    phases           stance / backlift / stride / contact / follow-through
    metrics          per-clip technique measurements
    rules            loads rules.yaml and scores checks
    report           one video -> JSON + HTML report
"""
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
BASE_DIR = PACKAGE_DIR.parent


@lru_cache(maxsize=1)
def settings() -> dict:
    import yaml
    with open(PACKAGE_DIR / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pose_model_path(name: str | None = None) -> Path:
    """Path of the MediaPipe pose model called `name` (lite | full | heavy); default from settings.yaml."""
    s = settings()
    name = name or s["pose_model"]
    if name not in s["pose_models"]:
        raise ValueError(f"unknown pose model {name!r}; choose from {list(s['pose_models'])}")
    path = BASE_DIR / s["pose_models"][name]
    if not path.exists():
        raise FileNotFoundError(f"pose model file missing: {path}")
    return path
