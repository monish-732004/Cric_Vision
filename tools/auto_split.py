"""Automatically detect and cut individual shot clips from compilation videos."""
from __future__ import annotations

import argparse
import subprocess
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
VIDEO_DIR = BASE_DIR / "data" / "raw" / "videos"
CLIPS_DIR = BASE_DIR / "data" / "raw" / "clips"

VIDEO_TO_LABEL: dict[str, str] = {
    "bouncer.mp4":       "bouncer",
    "cover drive.mp4":   "cover_drive",
    "pull shot.mp4":     "pull_shot",
    "spin.mp4":          "spin",
    "square drive.mp4":  "square_drive",
    "straight drive.mp4": "straight_drive",
    "straight shot.mp4":  "straight_drive",
    "sweep shot.mp4":    "sweep_shot",
    "swing.mp4":         "swing",
    "yorker.mp4":        "yorker",
}


def detect_scenes(video_path: Path, threshold: float = 27.0) -> list[tuple[float, float]]:
    from scenedetect import open_video, SceneManager, ContentDetector

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))
    scene_manager.detect_scenes(video)
    scenes = scene_manager.get_scene_list()
    return [(s[0].seconds, s[1].seconds) for s in scenes]


def save_clip(video_path: Path, start: float, end: float, out_path: Path) -> None:
    duration = end - start
    cmd = [
        "ffmpeg",
        "-ss", str(start),
        "-i", str(video_path),
        "-t", str(duration),
        "-c:v", "libx264", "-crf", "23", "-preset", "fast",
        "-c:a", "aac",
        "-y",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def process_video(
    video_path: Path,
    threshold: float = 27.0,
    min_duration: float = 1.0,
    preview: bool = False,
) -> tuple[int, int]:
    label = VIDEO_TO_LABEL.get(video_path.name.lower())
    if label is None:
        # try case-insensitive match
        for k, v in VIDEO_TO_LABEL.items():
            if k.lower() == video_path.name.lower():
                label = v
                break
    if label is None:
        print(f"  ✗ Unknown video name: {video_path.name} — skipping")
        return 0, 0

    print(f"\n[{video_path.name}] → label: {label}")
    scenes = detect_scenes(video_path, threshold)
    print(f"  Detected {len(scenes)} scenes")

    saved = skipped = 0
    out_dir = CLIPS_DIR / label
    if not preview:
        out_dir.mkdir(parents=True, exist_ok=True)

    for start, end in scenes:
        dur = end - start
        if dur < min_duration:
            print(f"  ✗ {start:.1f}s–{end:.1f}s ({dur:.2f}s) — too short, skipped")
            skipped += 1
            continue

        if preview:
            print(f"  ✓ {start:.1f}s–{end:.1f}s ({dur:.2f}s) — [preview, not saved]")
            saved += 1
            continue

        short_id = uuid.uuid4().hex[:8]
        out_path = out_dir / f"clip_{label}_{short_id}.mp4"
        try:
            save_clip(video_path, start, end, out_path)
            print(f"  ✓ {start:.1f}s–{end:.1f}s ({dur:.2f}s) → {out_path.name}")
            saved += 1
        except subprocess.CalledProcessError as exc:
            print(f"  ✗ ffmpeg failed for {start:.1f}s–{end:.1f}s: {exc.stderr.decode(errors='replace')[:120]}")
            skipped += 1

    return saved, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-split compilation videos into clips")
    parser.add_argument("--video", help="Single video filename (e.g. bouncer.mp4)")
    parser.add_argument("--threshold", type=float, default=27.0,
                        help="ContentDetector threshold (default: 27.0)")
    parser.add_argument("--min-duration", type=float, default=1.0,
                        help="Minimum clip duration in seconds (default: 1.0)")
    parser.add_argument("--preview", action="store_true",
                        help="Detect scenes only, do not save files")
    args = parser.parse_args()

    if args.video:
        targets = [VIDEO_DIR / args.video]
    else:
        targets = sorted(VIDEO_DIR.glob("*.mp4"))

    if not targets:
        print(f"No videos found in {VIDEO_DIR}")
        return

    total_saved = total_skipped = 0
    for vp in targets:
        if not vp.exists():
            print(f"File not found: {vp}")
            continue
        s, sk = process_video(vp, args.threshold, args.min_duration, args.preview)
        total_saved += s
        total_skipped += sk

    print(f"\n{'='*50}")
    print(f"✓ Total saved:   {total_saved}")
    print(f"✗ Total skipped: {total_skipped}")
    print("="*50)

    if total_saved > 0 and not args.preview:
        print("\nNext step: python scripts/preprocess_all.py")


if __name__ == "__main__":
    main()
