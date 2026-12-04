"""
preprocess_cricshot10k.py — Run MediaPipe preprocessing on CricShot10k clips.

Usage:
    python scripts/preprocess_cricshot10k.py              # process all 15 classes
    python scripts/preprocess_cricshot10k.py --class cover_drive   # one class only
    python scripts/preprocess_cricshot10k.py --no-resume  # reprocess everything

Output:
    data/processed/cricshot10k/{label}/{stem}.npy
    data/processed/cricshot10k_manifest.csv

Columns in manifest:
    clip_path, label, npy_path, num_frames, feature_shape, status, error_msg
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent
CRICSHOT_DIR = BASE_DIR / "data" / "CricShot10k-main" / "CricShot10k-main"
PROCESSED_DIR = BASE_DIR / "data" / "processed" / "cricshot10k"
MANIFEST_PATH = BASE_DIR / "data" / "processed" / "cricshot10k_manifest.csv"

# ── Class name → label mapping ────────────────────────────────────────────────
# Maps folder names (as they appear in the extracted archive) to snake_case labels.
# Handles folders named with spaces, title case, or already snake_case.
CLASS_MAP = {
    # Title-case with spaces (most likely from archive)
    "Cover Drive":     "cover_drive",
    "Defensive":       "defensive",
    "Down The Wicket": "down_the_wicket",
    "Flick":           "flick",
    "Hook":            "hook",
    "Late Cut":        "late_cut",
    "Lofted Legside":  "lofted_legside",
    "Lofted Offside":  "lofted_offside",
    "Pull":            "pull",
    "Reverse Sweep":   "reverse_sweep",
    "Scoop":           "scoop",
    "Square Cut":      "square_cut",
    "Straight Drive":  "straight_drive",
    "Sweep":           "sweep",
    "Upper Cut":       "upper_cut",
    # Snake_case variants (if archive already uses them)
    "cover_drive":     "cover_drive",
    "defensive":       "defensive",
    "down_the_wicket": "down_the_wicket",
    "flick":           "flick",
    "hook":            "hook",
    "late_cut":        "late_cut",
    "lofted_legside":  "lofted_legside",
    "lofted_offside":  "lofted_offside",
    "pull":            "pull",
    "reverse_sweep":   "reverse_sweep",
    "scoop":           "scoop",
    "square_cut":      "square_cut",
    "straight_drive":  "straight_drive",
    "sweep":           "sweep",
    "upper_cut":       "upper_cut",
}

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}
TIMEOUT_SECONDS  = 90  # per clip


# ── Preprocessing call ────────────────────────────────────────────────────────

def preprocess_clip(clip_path: Path, label: str, out_npy: Path) -> dict:
    """
    Call the existing PreprocessingPipeline via subprocess.
    Returns a result dict with status, num_frames, feature_shape, error_msg.
    """
    out_npy.parent.mkdir(parents=True, exist_ok=True)

    # Inline runner script so we don't need to modify the pipeline module
    runner = f"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, r"{BASE_DIR}")
from src.preprocessing.pipeline import PreprocessingPipeline

pipeline = PreprocessingPipeline()
result = pipeline.run(r"{clip_path}", action_type="{label}")

if result is None or result.get("feature_matrix") is None:
    print("FAILED: pipeline returned None", flush=True)
    sys.exit(1)

fm = result["feature_matrix"]
np.save(r"{out_npy}", fm)
print(f"OK {{fm.shape[0]}} {{fm.shape}}", flush=True)
"""

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True, text=True,
            timeout=TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return {"status": "failed", "num_frames": 0,
                "feature_shape": "", "error_msg": "timeout"}

    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    if proc.returncode == 0 and stdout.startswith("OK"):
        parts = stdout.split()           # ["OK", "90", "(90,", "132)"]
        num_frames = int(parts[1]) if len(parts) > 1 else 0
        feat_shape = " ".join(parts[2:]) if len(parts) > 2 else ""
        return {"status": "ok", "num_frames": num_frames,
                "feature_shape": feat_shape, "error_msg": ""}
    else:
        err = (stdout + " " + stderr)[-300:].strip()
        return {"status": "failed", "num_frames": 0,
                "feature_shape": "", "error_msg": err}


# ── Manifest helpers ──────────────────────────────────────────────────────────

def load_existing_manifest() -> set:
    """Return set of already-processed clip paths (status==ok)."""
    done = set()
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status") == "ok":
                    done.add(row["clip_path"])
    return done


def append_row(writer, row: dict):
    writer.writerow(row)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess CricShot10k clips through MediaPipe pipeline."
    )
    parser.add_argument("--class", dest="only_class", default=None,
                        help="Process only this label (e.g. cover_drive)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Reprocess clips even if .npy already exists")
    args = parser.parse_args()

    if not CRICSHOT_DIR.exists():
        print(f"ERROR: CricShot10k folder not found at:\n  {CRICSHOT_DIR}")
        print("Check that you extracted the archives into data/CricShot10k-main/CricShot10k-main/")
        sys.exit(1)

    # Discover class folders
    class_folders = sorted(
        d for d in CRICSHOT_DIR.iterdir()
        if d.is_dir() and d.name in CLASS_MAP
    )
    if not class_folders:
        print(f"ERROR: No recognised class folders found in {CRICSHOT_DIR}")
        print(f"Found: {[d.name for d in CRICSHOT_DIR.iterdir() if d.is_dir()]}")
        print(f"Expected one of: {list(CLASS_MAP.keys())[:5]} …")
        sys.exit(1)

    if args.only_class:
        class_folders = [f for f in class_folders if CLASS_MAP[f.name] == args.only_class]
        if not class_folders:
            print(f"ERROR: Class '{args.only_class}' not found.")
            sys.exit(1)

    resume = not args.no_resume
    done_set = load_existing_manifest() if resume else set()

    # Open manifest for appending
    manifest_exists = MANIFEST_PATH.exists() and resume
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if manifest_exists else "w"
    fieldnames = ["clip_path", "label", "npy_path",
                  "num_frames", "feature_shape", "status", "error_msg"]

    total_ok = total_fail = total_skip = 0
    t0 = time.time()

    with open(MANIFEST_PATH, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not manifest_exists:
            writer.writeheader()

        for class_dir in class_folders:
            label = CLASS_MAP[class_dir.name]
            clips = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix in VIDEO_EXTENSIONS
            )

            print(f"\n{'─'*60}")
            print(f"  Class : {label}  ({len(clips)} clips in {class_dir.name})")

            for clip in clips:
                clip_str = str(clip)
                if clip_str in done_set:
                    total_skip += 1
                    continue

                out_npy = PROCESSED_DIR / label / (clip.stem + ".npy")

                if resume and out_npy.exists():
                    total_skip += 1
                    done_set.add(clip_str)
                    continue

                result = preprocess_clip(clip, label, out_npy)
                row = {
                    "clip_path":     clip_str,
                    "label":         label,
                    "npy_path":      str(out_npy) if result["status"] == "ok" else "",
                    "num_frames":    result["num_frames"],
                    "feature_shape": result["feature_shape"],
                    "status":        result["status"],
                    "error_msg":     result["error_msg"],
                }
                append_row(writer, row)
                f.flush()

                sym = "✓" if result["status"] == "ok" else "✗"
                print(f"    {sym}  {clip.name:<50}  "
                      f"frames={result['num_frames']}  {result['error_msg'][:60]}")

                if result["status"] == "ok":
                    total_ok += 1
                else:
                    total_fail += 1

    elapsed = time.time() - t0
    print(f"\n{'═'*60}")
    print(f"  Done in {elapsed/60:.1f} min")
    print(f"  ✓  OK      : {total_ok}")
    print(f"  ✗  Failed  : {total_fail}")
    print(f"  –  Skipped : {total_skip}  (already processed)")
    print(f"  Manifest   → {MANIFEST_PATH}")
    print(f"{'═'*60}")

    if total_ok > 0:
        print(f"\n  Next step:")
        print(f"    python scripts/split_dataset.py --manifest {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
