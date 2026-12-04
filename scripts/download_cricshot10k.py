"""Download and extract CricShot10k class archives from Google Drive.

The full dataset lives in a single Drive folder (ID below). This script
downloads either the whole folder at once (recommended) or individual class
archives when per-class file IDs are provided.

Usage:
    python scripts/download_cricshot10k.py            # download folder method
    python scripts/download_cricshot10k.py --per-file # use per-class file IDs
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import gdown

# ── Drive IDs ────────────────────────────────────────────────────────────────

DATASET_FOLDER_ID = "13dQHHW8v9gt_jIssQ5PTrJToWGUXvZey"

# Fill these in after browsing the Drive folder above and noting each
# archive's file ID (right-click → Share → Copy link, extract the id= part).
# Keys must match the folder names exactly as they appear in Drive.
CLASS_FILE_IDS: dict[str, str] = {
    "Cover Drive":      "TODO",
    "Defensive":        "TODO",
    "Down The Wicket":  "TODO",
    "Flick":            "TODO",
    "Hook":             "TODO",
    "Late Cut":         "TODO",
    "Lofted Legside":   "TODO",
    "Lofted Offside":   "TODO",
    "Pull":             "TODO",
    "Reverse Sweep":    "TODO",
    "Scoop":            "TODO",
    "Square Cut":       "TODO",
    "Straight Drive":   "TODO",
    "Sweep":            "TODO",
    "Upper Cut":        "TODO",
}

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "video" / "cricshot10k"


def to_snake(name: str) -> str:
    return name.lower().replace(" ", "_")


# ── Download helpers ──────────────────────────────────────────────────────────

def download_folder_method() -> None:
    """Download the entire dataset folder in one gdown call, then extract."""
    print(f"Downloading full CricShot10k folder from Drive …")
    print(f"  folder ID : {DATASET_FOLDER_ID}")
    print(f"  output    : {VIDEO_DIR}\n")

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = VIDEO_DIR / "_download_tmp"
    tmp_dir.mkdir(exist_ok=True)

    gdown.download_folder(
        id=DATASET_FOLDER_ID,
        output=str(tmp_dir),
        quiet=False,
        use_cookies=False,
    )

    # Locate and extract any archives that landed in tmp_dir
    archives = list(tmp_dir.rglob("*.zip")) + list(tmp_dir.rglob("*.tar.gz"))
    if not archives:
        print("\nNo archives found in download — the folder may already contain "
              "extracted clips. Moving files as-is.")
        for item in tmp_dir.iterdir():
            dest = VIDEO_DIR / item.name
            if not dest.exists():
                shutil.move(str(item), str(dest))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    for archive in archives:
        class_name = archive.stem.replace("_", " ").title()
        snake = to_snake(class_name)
        out_dir = VIDEO_DIR / snake
        if out_dir.exists() and any(out_dir.iterdir()):
            clips = sum(1 for _ in out_dir.rglob("*.mp4"))
            print(f"  skip  {class_name} — already extracted ({clips} clips)")
            continue
        print(f"  extract {archive.name} → {out_dir.name}/", end="", flush=True)
        out_dir.mkdir(exist_ok=True)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(out_dir)
        else:
            import tarfile
            with tarfile.open(archive) as tf:
                tf.extractall(out_dir)
        clips = sum(1 for _ in out_dir.rglob("*.mp4"))
        print(f" done ({clips} clips)")

    shutil.rmtree(tmp_dir, ignore_errors=True)


def download_per_file_method() -> None:
    """Download and extract each class archive individually using CLASS_FILE_IDS."""
    missing = [c for c, fid in CLASS_FILE_IDS.items() if fid == "TODO"]
    if missing:
        print("ERROR: The following class file IDs are still set to 'TODO':")
        for c in missing:
            print(f"  {c}")
        print("\nBrowse the Drive folder below, copy each file's ID, and fill in "
              "CLASS_FILE_IDS at the top of this script:\n"
              f"  https://drive.google.com/drive/folders/{DATASET_FOLDER_ID}")
        sys.exit(1)

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    for class_name, file_id in CLASS_FILE_IDS.items():
        snake = to_snake(class_name)
        out_dir = VIDEO_DIR / snake
        archive_path = VIDEO_DIR / f"{snake}.zip"

        if out_dir.exists() and any(out_dir.iterdir()):
            clips = sum(1 for _ in out_dir.rglob("*.mp4"))
            print(f"  skip  {class_name} — already extracted ({clips} clips)")
            continue

        print(f"  Downloading {class_name} …", end="", flush=True)
        gdown.download(
            id=file_id,
            output=str(archive_path),
            quiet=True,
        )
        print(" extracting …", end="", flush=True)
        out_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(out_dir)
        archive_path.unlink(missing_ok=True)
        clips = sum(1 for _ in out_dir.rglob("*.mp4"))
        print(f" done ({clips} clips)")


# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary() -> None:
    print(f"\n{'='*55}")
    total = 0
    for class_dir in sorted(VIDEO_DIR.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("_"):
            continue
        clips = sum(1 for _ in class_dir.rglob("*.mp4"))
        total += clips
        warn = " ⚠ empty" if clips == 0 else ""
        print(f"  {class_dir.name:<22} {clips:>5} clips{warn}")
    print(f"  {'TOTAL':<22} {total:>5} clips")
    print("="*55)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download CricShot10k video archives from Google Drive."
    )
    parser.add_argument(
        "--per-file",
        action="store_true",
        help="Download each class archive individually using CLASS_FILE_IDS dict "
             "(requires filling in file IDs first).",
    )
    args = parser.parse_args()

    if args.per_file:
        download_per_file_method()
    else:
        download_folder_method()

    print_summary()


if __name__ == "__main__":
    main()
