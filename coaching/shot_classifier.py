"""Shot tagging with the frozen final classifier (centre_crop, seed 42).

The classifier was frozen after the single test read in docs/final_results.md. This module
only loads it; nothing here trains or changes it.

Input pipeline (identical to scripts/extract_frame_features.py --centre-crop):
first 90 frames -> centred square crop -> 224x224 -> ImageNet normalisation ->
EfficientNet-B0 (frozen) -> 1280-dim per frame -> train-split normalisation -> BiLSTM.

The 8 classes are the CricShot10k broadcast classes. There is no drive class: cover and
straight drive were dropped from training, so a drive can never be predicted correctly.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from coaching import BASE_DIR

sys.path.insert(0, str(BASE_DIR / "scripts"))
from evaluate import CLASSES, ShotClassifier  # noqa: E402
from extract_frame_features import extract, read_frames  # noqa: E402

MODEL_DIR = BASE_DIR / "models" / "exp18_centre_crop"
CHECKPOINT = MODEL_DIR / "centre_crop_best.pt"
STATS_PREFIX = "centregrp"
SEQ_LEN = 90


@lru_cache(maxsize=1)
def _load():
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    backbone.classifier = torch.nn.Identity()
    backbone.eval()
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    head = ShotClassifier(input_dim=1280, hidden=256, layers=2, num_classes=len(CLASSES))
    head.load_state_dict(ckpt["model"])
    head.eval()
    mean = np.load(MODEL_DIR / f"feature_mean_{STATS_PREFIX}.npy")
    std = np.load(MODEL_DIR / f"feature_std_{STATS_PREFIX}.npy")
    return backbone, head, mean, std


def probabilities_from_features(feats: np.ndarray) -> np.ndarray:
    """Class probabilities from cached (T, 1280) centre-crop features."""
    _, head, mean, std = _load()
    mat = ((feats.astype(np.float32)[:SEQ_LEN] - mean) / (std + 1e-8)).astype(np.float32)
    x = torch.from_numpy(mat).unsqueeze(0)
    n = torch.tensor([len(mat)], dtype=torch.long)
    with torch.no_grad():
        return torch.softmax(head(x, n), dim=1)[0].numpy()


def predict_shot(video_path: str | Path) -> dict:
    """Top-1 shot, its confidence and the top-2 shots for one video.

    Returns {"shot", "confidence", "top2": [(shot, prob), (shot, prob)], "probs": {class: prob}}.
    """
    backbone, _, _, _ = _load()
    frames = read_frames(Path(video_path), box="centre")
    feats = extract(backbone, frames, batch_size=32)
    probs = probabilities_from_features(feats)
    order = np.argsort(-probs)
    return {
        "shot": CLASSES[order[0]],
        "confidence": float(probs[order[0]]),
        "top2": [(CLASSES[i], float(probs[i])) for i in order[:2]],
        "probs": {c: float(p) for c, p in zip(CLASSES, probs)},
    }
