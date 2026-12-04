"""Logistic regression on mean-pooled EfficientNet-B0 frame vectors (grouped split).

Each clip becomes the average of its real frames, using the frames_effnet normalisation.
C is chosen on val accuracy, the same criterion frames_effnet uses to pick its best epoch.
The test set is not read.

Usage:
    py -3 scripts/frames_meanpool_lr.py
"""
from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from train import BASE_DIR, CLASSES, FRAME_DIR, LABEL2IDX, LABEL_REMAP

C_GRID = [0.01, 0.1, 1.0]
SEQ_LEN = 90
SEED = 42


def load_split(csv_path: Path, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status", "ok") not in {"ok", "success"}:
                continue
            label = LABEL_REMAP.get(row["label"], row["label"])
            if label not in LABEL2IDX:
                continue
            path = FRAME_DIR / row["label"] / f"{Path(row['npy_path']).stem}.npy"
            mat = np.load(path).astype(np.float32)[:SEQ_LEN]
            xs.append(((mat - mean) / (std + 1e-8)).mean(axis=0))
            ys.append(LABEL2IDX[label])
    return np.stack(xs), np.array(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/processed/cricshot10k_v2_vidgrp_train.csv")
    ap.add_argument("--val", default="data/processed/cricshot10k_v2_vidgrp_val.csv")
    ap.add_argument("--stats-dir", default="models/exp10_frames_effnet")
    ap.add_argument("--stats-prefix", default="framesgrp")
    ap.add_argument("--out-dir", default="models/exp11_frames_meanpool_lr")
    ap.add_argument("--report", default="docs/eval/exp11_frames_meanpool_lr_val.txt")
    args = ap.parse_args()

    stats = BASE_DIR / args.stats_dir
    mean = np.load(stats / f"feature_mean_{args.stats_prefix}.npy")
    std = np.load(stats / f"feature_std_{args.stats_prefix}.npy")
    x_train, y_train = load_split(BASE_DIR / args.train, mean, std)
    x_val, y_val = load_split(BASE_DIR / args.val, mean, std)
    print(f"train {x_train.shape}, val {x_val.shape}")

    lines = []
    best = None
    for c in C_GRID:
        # class_weight="balanced" stands in for the inverse-frequency loss in frames_effnet.
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=SEED)
        model.fit(x_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(x_train))
        pred = model.predict(x_val)
        val_acc = accuracy_score(y_val, pred)
        macro = f1_score(y_val, pred, average="macro")
        lines.append(f"C={c:<5} train={train_acc:.1%} val={val_acc:.1%} macro_f1={macro:.3f} "
                     f"iterations={int(model.n_iter_[0])}")
        print(lines[-1], flush=True)
        if best is None or val_acc > best[0]:
            best = (val_acc, c, model, pred, train_acc)

    val_acc, c, model, pred, train_acc = best
    labels = list(range(len(CLASSES)))
    report = classification_report(y_val, pred, labels=labels, target_names=CLASSES, digits=3)
    cm = confusion_matrix(y_val, pred, labels=labels)
    confusions = sorted(((cm[i, j], CLASSES[i], CLASSES[j]) for i in labels for j in labels if i != j),
                        reverse=True)[:5]
    lines += ["", f"Selected C={c}: train {train_acc:.1%}, val {val_acc:.1%}, "
                  f"gap {(train_acc - val_acc) * 100:.1f} pts", "", report,
              "Confusion matrix (rows=true, cols=predicted; order as above):", str(cm), "",
              "Top confusions:"]
    lines += [f"  {t} -> {p}: {n}" for n, t, p in confusions]

    out_dir = BASE_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "frames_meanpool_lr.pkl", "wb") as f:
        pickle.dump({"model": model, "C": c, "classes": CLASSES,
                     "stats": f"{args.stats_dir}/feature_*_{args.stats_prefix}.npy"}, f)
    report_path = BASE_DIR / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[len(C_GRID):]))


if __name__ == "__main__":
    main()
