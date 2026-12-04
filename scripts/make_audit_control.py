"""Build the control set for the blind label audit: random val clips, not picked by model errors.

20 down_the_wicket and 20 lofted (legside and offside pooled) val clips, drawn with seed 1
regardless of prediction, excluding the 80 clips in docs/eval/lofted_vs_dtw.csv. The
frames_effnet prediction is stored for the analysis afterwards; the audit tool never shows it.

Output: docs/eval/audit_control.csv, shuffled, with the same columns as lofted_vs_dtw.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import CLASSES, LABEL2IDX, LABEL_REMAP, ShotClassifier, prepare_sample
from split_dataset import video_id

BASE_DIR = Path(__file__).resolve().parent.parent
OUT = BASE_DIR / "docs" / "eval" / "audit_control.csv"
N_PER_CLASS = 20
SEED = 1


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; not overwriting it")
    proc = BASE_DIR / "data" / "processed"
    man = pd.read_csv(proc / "cricshot10k_v2_manifest.csv")
    clip_of = dict(zip(man.npy_path, man.clip_path))
    val = pd.read_csv(proc / "cricshot10k_v2_vidgrp_val.csv")
    val["true_merged"] = val.label.map(lambda l: LABEL_REMAP.get(l, l))
    val["clip_path"] = val.npy_path.map(clip_of)
    audited = set(pd.read_csv(BASE_DIR / "docs" / "eval" / "lofted_vs_dtw.csv").clip_path)
    pool = val[val.true_merged.isin(["down_the_wicket", "lofted"]) & ~val.clip_path.isin(audited)]
    print("pool after excluding audited clips:", pool.true_merged.value_counts().to_dict())

    picked = pd.concat([pool[pool.true_merged == c].sample(N_PER_CLASS, random_state=SEED)
                        for c in ["down_the_wicket", "lofted"]])
    picked = picked.sample(frac=1, random_state=SEED)

    d = BASE_DIR / "models" / "exp10_frames_effnet"
    ckpt = torch.load(d / "frames_effnet_best.pt", map_location="cpu", weights_only=False)
    mean, std = np.load(d / "feature_mean_framesgrp.npy"), np.load(d / "feature_std_framesgrp.npy")
    model = ShotClassifier(input_dim=1280, hidden=256, layers=2, num_classes=len(CLASSES))
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows = []
    with torch.no_grad():
        for r in picked.itertuples():
            npy = proc / "frame_features_effb0" / r.label / f"{Path(r.npy_path).stem}.npy"
            x, n = prepare_sample(npy, mean, std, 90, frames=True)
            p = torch.softmax(model(x, n), dim=1)[0]
            rows.append({"clip_path": r.clip_path, "video_id": video_id(r.clip_path),
                         "true_label": r.label, "true_merged": r.true_merged,
                         "predicted": CLASSES[int(p.argmax())],
                         "p_down_the_wicket": round(float(p[LABEL2IDX["down_the_wicket"]]), 3),
                         "p_lofted": round(float(p[LABEL2IDX["lofted"]]), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} clips from {out.video_id.nunique()} videos -> {OUT}")
    print(out.true_label.value_counts().to_string())
    print("frames_effnet prediction by class:")
    print(pd.crosstab(out.true_merged, out.predicted).to_string())


if __name__ == "__main__":
    main()
