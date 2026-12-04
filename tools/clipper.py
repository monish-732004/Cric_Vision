"""Streamlit manual clipper for labelling cricket shots and deliveries."""
from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).parent.parent
VIDEO_DIR = BASE_DIR / "data" / "raw" / "videos"
CLIPS_DIR = BASE_DIR / "data" / "raw" / "clips"

LABEL_OPTIONS = sorted([
    "bouncer", "cover_drive", "pull_shot", "spin",
    "square_drive", "straight_drive", "sweep_shot", "swing", "yorker",
])

VIDEO_TO_LABEL: dict[str, str] = {
    "bouncer.mp4":        "bouncer",
    "cover drive.mp4":    "cover_drive",
    "pull shot.mp4":      "pull_shot",
    "spin.mp4":           "spin",
    "square drive.mp4":   "square_drive",
    "straight drive.mp4": "straight_drive",
    "sweep shot.mp4":     "sweep_shot",
    "swing.mp4":          "swing",
    "yorker.mp4":         "yorker",
}


def get_video_info(video_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=duration,r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    lines = result.stdout.strip().splitlines()
    fps_raw = lines[0] if len(lines) > 0 else "30/1"
    duration = float(lines[1]) if len(lines) > 1 else 0.0
    num, den = (int(x) for x in fps_raw.split("/"))
    fps = num / den if den else 30.0
    frame_count = int(duration * fps)
    return {"duration": duration, "fps": fps, "fps_raw": fps_raw, "frame_count": frame_count}


def cut_clip(video_path: Path, start: float, end: float, label: str) -> Path:
    out_dir = CLIPS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    short_id = uuid.uuid4().hex[:8]
    out_path = out_dir / f"clip_{label}_{short_id}.mp4"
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
    return out_path


def count_clips(label: str) -> int:
    d = CLIPS_DIR / label
    return len(list(d.glob("*.mp4"))) if d.exists() else 0


def main() -> None:
    st.set_page_config(page_title="CricVision Clipper", layout="wide")
    st.title("CricVision Clipper")

    # --- Session state ---
    if "last_msg" not in st.session_state:
        st.session_state.last_msg = None

    # --- File picker ---
    mp4_files = sorted(VIDEO_DIR.glob("*.mp4")) if VIDEO_DIR.exists() else []
    if not mp4_files:
        st.error(f"No .mp4 files found in {VIDEO_DIR}")
        st.stop()

    selected_name = st.selectbox("Select video", [f.name for f in mp4_files])
    selected_path = VIDEO_DIR / selected_name

    info = get_video_info(selected_path)
    duration = info["duration"]
    fps = info["fps"]
    frame_count = info["frame_count"]

    with open(selected_path, "rb") as f:
        st.video(f.read())
    st.caption(
        f"**{selected_name}** · {duration:.1f}s · {fps:.2f} fps · {frame_count} frames"
    )

    st.divider()

    # --- Label ---
    auto_label = VIDEO_TO_LABEL.get(selected_name, LABEL_OPTIONS[0])
    default_idx = LABEL_OPTIONS.index(auto_label) if auto_label in LABEL_OPTIONS else 0
    selected_label = st.selectbox("Label", LABEL_OPTIONS, index=default_idx)

    # --- Time inputs ---
    col1, col2 = st.columns(2)
    with col1:
        start_str = st.text_input("Start time (seconds)", placeholder="e.g. 1.3")
    with col2:
        end_str = st.text_input("End time (seconds)", placeholder="e.g. 3.8")

    # --- Validation ---
    errors: list[str] = []
    start_val: float | None = None
    end_val: float | None = None

    if start_str:
        try:
            start_val = float(start_str)
        except ValueError:
            errors.append("Start time must be a number.")

    if end_str:
        try:
            end_val = float(end_str)
        except ValueError:
            errors.append("End time must be a number.")

    if start_val is not None and end_val is not None:
        if end_val <= start_val:
            errors.append("End time must be after start time.")
        if duration > 0 and end_val > duration:
            errors.append(f"End time ({end_val}s) exceeds video duration ({duration:.1f}s).")
        clip_dur = end_val - start_val
        if clip_dur < 0.3:
            errors.append(f"Clip too short ({clip_dur:.2f}s) — minimum 0.3s.")

    for err in errors:
        st.error(err)

    valid = (
        start_val is not None
        and end_val is not None
        and len(errors) == 0
    )

    if valid:
        st.success(f"Clip duration: {end_val - start_val:.2f}s ✅")

    # --- Save button ---
    if st.button("Save Clip", type="primary", disabled=not valid):
        try:
            out_path = cut_clip(selected_path, start_val, end_val, selected_label)
            size_kb = out_path.stat().st_size // 1024
            st.session_state.last_msg = (
                "success",
                f"✅ Saved: {out_path.name} ({size_kb} KB)",
            )
            st.rerun()
        except subprocess.CalledProcessError as exc:
            st.error(f"ffmpeg failed: {exc.stderr.decode(errors='replace')}")

    if st.session_state.last_msg:
        kind, msg = st.session_state.last_msg
        if kind == "success":
            st.success(msg)

    # --- Clip counts ---
    st.divider()
    st.subheader("Clip counts per label")
    cols = st.columns(3)
    for i, label in enumerate(LABEL_OPTIONS):
        n = count_clips(label)
        badge = "✅" if n >= 30 else ("⚠️" if n >= 10 else "❌")
        cols[i % 3].metric(f"{badge} {label}", n)

    st.caption("Tip: For bulk splitting, use `python tools/auto_split.py`")


if __name__ == "__main__":
    main()
