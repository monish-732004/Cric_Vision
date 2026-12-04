"""Choose the shot-tag confidence threshold on VAL, then report it once on TEST.

Threshold = the lowest top-1 confidence t at which val precision (accuracy of the clips with
confidence >= t) is at least 85 %. The test set is only reported at that fixed t, with no tuning.

Writes per-clip predictions to docs/eval/final_centre_crop_{val,test}_predictions.csv.

Usage:
    py -3 scripts/shot_confidence_threshold.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from coaching.shot_classifier import CLASSES, probabilities_from_features  # noqa: E402

LABEL_REMAP = {"lofted_legside": "lofted", "lofted_offside": "lofted"}
CACHE = BASE_DIR / "data" / "processed" / "frame_features_effb0_centre"
TARGET_PRECISION = 0.85


def predictions(split: str) -> pd.DataFrame:
    df = pd.read_csv(BASE_DIR / f"data/processed/cricshot10k_v2_vidgrp_{split}.csv")
    rows = []
    for r in df.itertuples():
        label = LABEL_REMAP.get(r.label, r.label)
        if label not in CLASSES or getattr(r, "status", "ok") not in {"ok", "success"}:
            continue
        p = probabilities_from_features(np.load(CACHE / r.label / f"{Path(r.npy_path).stem}.npy"))
        order = np.argsort(-p)
        rows.append({"npy_path": r.npy_path, "true": label, "pred": CLASSES[order[0]],
                     "second": CLASSES[order[1]], "confidence": float(p[order[0]]),
                     **{f"p_{c}": float(v) for c, v in zip(CLASSES, p)}})
    return pd.DataFrame(rows)


def at_threshold(df: pd.DataFrame, t: float) -> dict:
    kept = df[df.confidence >= t]
    return {"coverage": len(kept) / len(df), "precision": (kept.true == kept.pred).mean() if len(kept) else float("nan"),
            "n_kept": len(kept)}


def main() -> None:
    out = BASE_DIR / "docs" / "eval"
    val = predictions("val")
    val.to_csv(out / "final_centre_crop_val_predictions.csv", index=False)
    acc = (val.true == val.pred).mean()
    assert abs(acc - 0.7125) < 0.002, f"val accuracy {acc:.4f} does not reproduce the frozen 71.3 %"

    candidates = np.sort(val.confidence.unique())
    chosen = next((t for t in candidates if at_threshold(val, t)["precision"] >= TARGET_PRECISION), None)
    print(f"val: {len(val)} clips, top-1 {acc:.1%}, top-2 {((val.true == val.pred) | (val.true == val.second)).mean():.1%}")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s = at_threshold(val, t)
        print(f"  t={t:.1f}: precision {s['precision']:.1%}, coverage {s['coverage']:.1%}")
    s = at_threshold(val, chosen)
    print(f"CHOSEN on val: t={chosen:.4f} -> precision {s['precision']:.1%}, coverage {s['coverage']:.1%} ({s['n_kept']} clips)")

    test = predictions("test")
    test.to_csv(out / "final_centre_crop_test_predictions.csv", index=False)
    s = at_threshold(test, chosen)
    print(f"TEST (report only): {len(test)} clips, top-1 {(test.true == test.pred).mean():.1%}, "
          f"top-2 {((test.true == test.pred) | (test.true == test.second)).mean():.1%}, "
          f"at t={chosen:.4f}: precision {s['precision']:.1%}, coverage {s['coverage']:.1%} ({s['n_kept']} clips)")
    kept = test[test.confidence >= chosen]
    print("test clips kept per class (kept / total, precision):")
    for c in CLASSES:
        k = kept[kept.pred == c]
        print(f"  {c:16} predicted-and-kept {len(k):4d}  precision {(k.true == c).mean() if len(k) else float('nan'):.1%}"
              f"  | true clips kept {int((kept.true == c).sum())}/{int((test.true == c).sum())}")


if __name__ == "__main__":
    main()
