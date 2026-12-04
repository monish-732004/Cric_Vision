"""Non-neural baseline on per-clip summary features from the v2 grouped split.

Each of the 111 channels gets mean, std, min, max and its value at that channel's
peak-velocity frame (555 features). Hyperparameters are library defaults, not tuned.

Usage:
    python scripts/handcrafted_baseline.py --out docs/eval/handcrafted_baseline.txt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["defensive", "down_the_wicket", "flick", "hook",
           "late_cut", "lofted", "pull", "square_cut"]
LABEL2IDX = {c: i for i, c in enumerate(CLASSES)}
LABEL_REMAP = {"lofted_legside": "lofted", "lofted_offside": "lofted"}
SEED = 42


def summarise(mat: np.ndarray) -> np.ndarray:
    real = mat[np.any(mat != 0, axis=1)]
    if len(real) == 0:
        real = mat[:1]
    if len(real) > 1:
        peak = np.abs(np.diff(real, axis=0)).argmax(axis=0) + 1
    else:
        peak = np.zeros(real.shape[1], dtype=int)
    at_peak = real[peak, np.arange(real.shape[1])]
    return np.concatenate([real.mean(0), real.std(0), real.min(0), real.max(0), at_peak])


def load(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = LABEL_REMAP.get(row["label"], row["label"])
            if label in LABEL2IDX:
                X.append(summarise(np.load(row["npy_path"]).astype(np.float32)))
                y.append(LABEL2IDX[label])
    X, y = np.array(X), np.array(y)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite summary features in {csv_path}")
    return X, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="data/processed/cricshot10k_v2_vidgrp")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data = {s: load(Path(f"{args.prefix}_{s}.csv")) for s in ["train", "val", "test"]}
    Xtr, ytr = data["train"]

    lr = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", random_state=SEED))
    hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
    models = {"logistic_regression": lr, "hist_gradient_boosting": hgb}

    lines = [f"Features per clip: {Xtr.shape[1]}  |  clips: "
             + ", ".join(f"{s}={len(data[s][1])}" for s in data)]
    for name, model in models.items():
        model.fit(Xtr, ytr)
        if name == "logistic_regression":
            lines.append(f"LR iterations: {lr[-1].n_iter_[0]} of {lr[-1].max_iter}")
        lines.append(f"\n{name}")
        scores = {}
        for s, (X, y) in data.items():
            pred = model.predict(X)
            f1 = f1_score(y, pred, average=None, labels=range(len(CLASSES)), zero_division=0)
            scores[s] = f1
            lines.append(f"  {s:5} acc={accuracy_score(y, pred):.4f}  macro_f1={f1.mean():.4f}")
        lines.append(f"  {'class':<18}{'val F1':>8}{'test F1':>9}")
        for i, c in enumerate(CLASSES):
            lines.append(f"  {c:<18}{scores['val'][i]:>8.3f}{scores['test'][i]:>9.3f}")

    text = "\n".join(lines)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
