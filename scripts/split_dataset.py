"""Stratified train / val / test split from a preprocessing manifest CSV.

Default manifest : data/processed/manifest.csv (original pipeline)
CricShot10k      : data/processed/cricshot10k_manifest.csv

Usage:
    python scripts/split_dataset.py
    python scripts/split_dataset.py --manifest data/processed/cricshot10k_manifest.csv
    python scripts/split_dataset.py --manifest data/processed/cricshot10k_manifest.csv --val 0.15 --test 0.15
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

DEFAULT_MANIFEST = Path("data/processed/manifest.csv")
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
MIN_VAL_SAMPLES = 20


def video_id(clip_path: str) -> str:
    """Source-video id for a clip, e.g. 'vid100_14.avi' -> 'vid100'.

    CricShot10k names clips <video>_<clipindex>.avi. Multiple clips from one
    source video must stay in the same split, or near-duplicate poses leak
    across train/val and inflate validation accuracy.
    """
    stem = Path(clip_path).stem
    m = re.match(r"^(.*)_\d+$", stem)
    return m.group(1) if m else stem


def split_manifest(
    manifest_path: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    group_by_video: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train_df, val_df, test_df).

    group_by_video=False : stratified clip-level split (original behaviour).
    group_by_video=True  : all clips from one source video stay in one split
                           (no leakage), stratification dropped since groups
                           and strata can't both be honoured by GroupShuffleSplit.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    df = pd.read_csv(manifest_path)
    df = df[df["status"].isin({"success", "ok"})].copy()

    if df.empty:
        print("No successful clips in manifest.")
        sys.exit(1)

    # Derive npy_path: prefer the column if present, otherwise reconstruct
    if "npy_path" not in df.columns:
        processed_dir = manifest_path.parent
        def _to_npy(row: pd.Series) -> str:
            clip = Path(row["clip_path"])
            return str(processed_dir / row["label"] / f"{clip.stem}.npy")
        df["npy_path"] = df.apply(_to_npy, axis=1)

    # Ensure action_type column — default to "batting" for shot-only datasets
    if "action_type" not in df.columns:
        df["action_type"] = "batting"

    # Compute the video group BEFORE trimming columns (needs clip_path)
    if group_by_video:
        if "clip_path" not in df.columns:
            print("ERROR: --group-by-video needs a clip_path column in the manifest.")
            sys.exit(1)
        df["video_id"] = df["clip_path"].apply(video_id)

    keep = ["npy_path", "label", "action_type"] + (["video_id"] if group_by_video else [])
    df = df[keep]

    val_of_remainder = val_ratio / (train_ratio + val_ratio)

    if group_by_video:
        # StratifiedGroupKFold keeps class proportions balanced across folds AND
        # never lets one video span folds. Two passes carve test, then val.
        n_test = max(2, round(1.0 / test_ratio))                 # 0.15 -> 7 folds
        sgkf1 = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=42)
        tv_idx, test_idx = next(sgkf1.split(df, df["label"], df["video_id"]))
        train_val_df = df.iloc[tv_idx].reset_index(drop=True)
        test_df      = df.iloc[test_idx]

        n_val = max(2, round(1.0 / val_of_remainder))            # 0.176 -> 6 folds
        sgkf2 = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=42)
        tr_idx, val_idx = next(
            sgkf2.split(train_val_df, train_val_df["label"], train_val_df["video_id"])
        )
        train_df = train_val_df.iloc[tr_idx]
        val_df   = train_val_df.iloc[val_idx]

        _report_group_leakage(train_df, val_df, test_df)
        drop = ["video_id"]
    else:
        min_class_count = df["label"].value_counts().min()
        stratify_col = df["label"] if min_class_count >= 2 else None
        if stratify_col is None:
            small = df["label"].value_counts()[df["label"].value_counts() < 2].index.tolist()
            print(f"⚠ Stratified split skipped — classes with < 2 samples: {small}")
            print("  Falling back to non-stratified split.")

        train_val_df, test_df = train_test_split(
            df, test_size=test_ratio, stratify=stratify_col, random_state=42,
        )
        stratify_tv = train_val_df["label"] if stratify_col is not None else None
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_of_remainder, stratify=stratify_tv, random_state=42,
        )
        drop = []

    return (
        train_df.drop(columns=drop).reset_index(drop=True),
        val_df.drop(columns=drop).reset_index(drop=True),
        test_df.drop(columns=drop).reset_index(drop=True),
    )


def _report_group_leakage(train_df, val_df, test_df) -> None:
    """Assert no source video appears in more than one split."""
    tr, va, te = set(train_df["video_id"]), set(val_df["video_id"]), set(test_df["video_id"])
    overlaps = (tr & va) | (tr & te) | (va & te)
    n_vid = len(tr | va | te)
    print(f"\nVideo-grouped split : {n_vid} source videos "
          f"(train={len(tr)}, val={len(va)}, test={len(te)})")
    if overlaps:
        print(f"⚠ LEAKAGE: {len(overlaps)} videos span splits: {sorted(overlaps)[:5]} …")
    else:
        print("✓ No video appears in more than one split — leakage eliminated.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stratified train/val/test split from a preprocessing manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to the manifest CSV (default: {DEFAULT_MANIFEST}).",
    )
    parser.add_argument("--train", type=float, default=TRAIN_RATIO, help="Train fraction (default: 0.70).")
    parser.add_argument("--val",   type=float, default=VAL_RATIO,   help="Val fraction (default: 0.15).")
    parser.add_argument("--test",  type=float, default=TEST_RATIO,  help="Test fraction (default: 0.15).")
    parser.add_argument("--group-by-video", action="store_true",
                        help="Keep all clips from one source video in the same split (no leakage).")
    parser.add_argument("--out-prefix", default=None,
                        help="Override output filename prefix (e.g. 'cricshot10k_vidgrp').")
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}")
        sys.exit(1)

    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        print(f"ERROR: --train + --val + --test must equal 1.0 (got {total:.4f})")
        sys.exit(1)

    train_df, val_df, test_df = split_manifest(
        args.manifest, args.train, args.val, args.test,
        group_by_video=args.group_by_video,
    )

    # Output CSVs live next to the manifest, with a matching prefix
    if args.out_prefix:
        prefix = args.out_prefix + "_"
    else:
        stem = args.manifest.stem.replace("_manifest", "").replace("manifest", "")
        prefix = (stem + "_") if stem else ""
    out_dir = args.manifest.parent

    train_path = out_dir / f"{prefix}train.csv"
    val_path   = out_dir / f"{prefix}val.csv"
    test_path  = out_dir / f"{prefix}test.csv"

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path,   index=False)
    test_df.to_csv(test_path,  index=False)

    print(f"\nManifest : {args.manifest}")
    print(f"Split    : train={args.train:.0%}  val={args.val:.0%}  test={args.test:.0%}")
    print(f"\nTrain : {len(train_df):>5} samples  →  {train_path}")
    print(f"Val   : {len(val_df):>5} samples  →  {val_path}")
    print(f"Test  : {len(test_df):>5} samples  →  {test_path}")

    print("\nClass counts:")
    print(f"{'Label':<26} {'Train':>7} {'Val':>7} {'Test':>7}")
    print("-" * 52)
    all_labels = sorted(train_df["label"].unique())
    flagged = []
    for label in all_labels:
        t = (train_df["label"] == label).sum()
        v = (val_df["label"]   == label).sum()
        s = (test_df["label"]  == label).sum()
        warn = " ⚠" if (v < MIN_VAL_SAMPLES or s < MIN_VAL_SAMPLES) else ""
        if warn:
            flagged.append((label, v, s))
        print(f"{label:<26} {t:>7} {v:>7} {s:>7}{warn}")
    if flagged:
        print(f"\n⚠ {len(flagged)} class(es) below {MIN_VAL_SAMPLES} clips in val or test "
              f"(F1 on these will be high-variance):")
        for label, v, s in flagged:
            print(f"    {label:<26} val={v}  test={s}")


if __name__ == "__main__":
    main()
