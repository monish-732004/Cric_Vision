"""
preprocess_cricshot10k_v2.py — Pose (27) + Hands (84) = 111-dim features per frame.

Uses MediaPipe Tasks API (mediapipe >= 0.10 / 1.x).
Downloads hand_landmarker.task on first run if not present.

Reads clips that are 'ok' in cricshot10k_manifest.csv.
Saves (90, 111) .npy files to data/processed/cricshot10k_v2/{label}/{stem}.npy
Writes data/processed/cricshot10k_v2_manifest.csv

Features per frame (111 total):
  [0:8]    8 joint angles (degrees)
  [8:16]   8 angular velocities
  [16:24]  8 angular accelerations
  [24:27]  3 CoM x/y/z
  [27:69]  right hand — 14 landmarks × 3 (wrist-relative, scale-invariant)
  [69:111] left hand  — 14 landmarks × 3 (wrist-relative, scale-invariant)

Usage:
    python scripts/preprocess_cricshot10k_v2.py
    python scripts/preprocess_cricshot10k_v2.py --no-resume
"""

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE_DIR     = Path(__file__).parent.parent
MANIFEST_IN  = BASE_DIR / "data" / "processed" / "cricshot10k_manifest.csv"
PROCESSED_V2 = BASE_DIR / "data" / "processed" / "cricshot10k_v2"
MANIFEST_OUT = BASE_DIR / "data" / "processed" / "cricshot10k_v2_manifest.csv"

MAX_FRAMES = 90

# Model files (Tasks API)
POSE_MODEL_PATH = BASE_DIR / "pose_landmarker_lite.task"
HAND_MODEL_PATH = BASE_DIR / "hand_landmarker.task"
POSE_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
HAND_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# 14 hand landmarks to keep (indices into MediaPipe Hands 21-landmark set)
HAND_LANDMARKS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 17, 18, 20]
MIDDLE_MCP_POS = 9   # position of middle-finger MCP within HAND_LANDMARKS list

# Pose joint angle triples — same as feature_engineer.py
JOINT_ANGLES = [
    ("right_shoulder", "right_elbow",    "right_wrist"),
    ("left_shoulder",  "left_elbow",     "left_wrist"),
    ("right_hip",      "right_knee",     "right_ankle"),
    ("left_hip",       "left_knee",      "left_ankle"),
    ("right_shoulder", "right_hip",      "right_knee"),
    ("left_shoulder",  "left_hip",       "left_knee"),
    ("left_shoulder",  "right_shoulder", "right_elbow"),
    ("left_shoulder",  "left_hip",       "left_knee"),
]
LANDMARK_IDX = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24, "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}


def _ensure_model(path: Path, url: str) -> None:
    if not path.exists():
        print(f"  Downloading {path.name} …", flush=True)
        urllib.request.urlretrieve(url, path)
        print(f"  Saved → {path}", flush=True)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba, bc = a - b, c - b
    na, nc = np.linalg.norm(ba), np.linalg.norm(bc)
    if na < 1e-8 or nc < 1e-8:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))))


def _hand_vec(lms_21x3: np.ndarray) -> np.ndarray:
    """Convert 21×3 hand landmarks → 42-d wrist-relative scale-invariant vector."""
    sel  = lms_21x3[HAND_LANDMARKS].copy()    # (14, 3)
    sel -= sel[0]                              # wrist-relative
    scale = np.linalg.norm(sel[MIDDLE_MCP_POS])
    if scale > 1e-6:
        sel /= scale
    return sel.flatten().astype(np.float32)   # (42,)


def process_clip(
    clip_path: Path,
    pose_landmarker,
    hand_landmarker,
    mp_Image,
    mp_ImageFormat,
) -> np.ndarray | None:
    """
    Run Pose + Hands on every frame up to MAX_FRAMES.
    Returns float32 (MAX_FRAMES, 111) or None.
    """
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return None

    angle_rows: list[np.ndarray] = []
    com_rows:   list[np.ndarray] = []
    hands_rows: list[np.ndarray] = []

    while len(angle_rows) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp_Image(image_format=mp_ImageFormat.SRGB, data=rgb)

        # ── Pose ──────────────────────────────────────────────────────────────
        pose_res = pose_landmarker.detect(mp_img)
        if pose_res.pose_landmarks:
            lms = np.array(
                [[lm.x, lm.y, lm.z] for lm in pose_res.pose_landmarks[0]],
                dtype=np.float32,
            )  # (33, 3)
            a_vec = np.array(
                [_angle(lms[LANDMARK_IDX[a]], lms[LANDMARK_IDX[b]], lms[LANDMARK_IDX[c]])
                 for a, b, c in JOINT_ANGLES],
                dtype=np.float32,
            )
            com = lms.mean(axis=0)
        else:
            a_vec = np.zeros(8,  dtype=np.float32)
            com   = np.zeros(3,  dtype=np.float32)

        # ── Hands ──────────────────────────────────────────────────────────────
        hand_res  = hand_landmarker.detect(mp_img)
        right_42  = np.zeros(42, dtype=np.float32)
        left_42   = np.zeros(42, dtype=np.float32)
        if hand_res.hand_landmarks:
            for hand_lms, hand_info in zip(
                hand_res.hand_landmarks, hand_res.handedness
            ):
                lms_21 = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms],
                    dtype=np.float32,
                )
                vec  = _hand_vec(lms_21)
                side = hand_info[0].category_name   # "Right" or "Left"
                if side == "Right":
                    right_42 = vec
                else:
                    left_42 = vec

        angle_rows.append(a_vec)
        com_rows.append(com)
        hands_rows.append(np.concatenate([right_42, left_42]))  # 84

    cap.release()

    T = len(angle_rows)
    if T == 0:
        return None

    angle_seq = np.array(angle_rows, dtype=np.float32)   # (T, 8)
    com_seq   = np.array(com_rows,   dtype=np.float32)   # (T, 3)
    hands_seq = np.array(hands_rows, dtype=np.float32)   # (T, 84)

    # Smooth angles; compute velocity + acceleration
    try:
        from scipy.signal import savgol_filter
        smooth = savgol_filter(
            angle_seq, window_length=min(5, T),
            polyorder=min(1, T - 1), axis=0,
        )
    except Exception:
        smooth = angle_seq.copy()
    vel   = np.gradient(smooth, axis=0).astype(np.float32)
    accel = np.gradient(vel,    axis=0).astype(np.float32)

    pose_mat = np.concatenate([angle_seq, vel, accel, com_seq], axis=1)  # (T, 27)
    mat      = np.concatenate([pose_mat, hands_seq],             axis=1)  # (T, 111)

    if T < MAX_FRAMES:
        pad = np.zeros((MAX_FRAMES - T, 111), dtype=np.float32)
        mat = np.concatenate([mat, pad], axis=0)
    else:
        mat = mat[:MAX_FRAMES]

    return mat.astype(np.float32)  # (MAX_FRAMES, 111)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="v2 feature extraction: pose (27) + hands (84) = 111/frame."
    )
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if not MANIFEST_IN.exists():
        print(f"ERROR: manifest not found: {MANIFEST_IN}")
        sys.exit(1)

    # Ensure model files
    _ensure_model(POSE_MODEL_PATH, POSE_MODEL_URL)
    _ensure_model(HAND_MODEL_PATH, HAND_MODEL_URL)

    # Load Tasks API
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH)),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    # Read ok clips from v1 manifest
    ok_clips: list[dict] = []
    with open(MANIFEST_IN, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") in {"ok", "success"}:
                ok_clips.append(row)
    print(f"Source clips (v1 manifest): {len(ok_clips)}")

    # Resume: load already-done v2 clips
    done_set: set[str] = set()
    if not args.no_resume and MANIFEST_OUT.exists():
        with open(MANIFEST_OUT, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status") == "ok":
                    done_set.add(row["clip_path"])
    print(f"Already done (v2):          {len(done_set)}")
    print(f"To process:                 {len(ok_clips) - len(done_set)}\n")

    PROCESSED_V2.mkdir(parents=True, exist_ok=True)

    fieldnames = ["clip_path", "label", "npy_path",
                  "num_frames", "feature_shape", "status", "error_msg"]
    manifest_exists = MANIFEST_OUT.exists() and not args.no_resume
    mode = "a" if manifest_exists else "w"

    total_ok = total_fail = total_skip = 0
    t0 = time.time()

    with (
        mp_vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
        mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_lm,
        open(MANIFEST_OUT, mode, newline="", encoding="utf-8") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not manifest_exists:
            writer.writeheader()

        for i, row in enumerate(ok_clips):
            clip_path = Path(row["clip_path"])
            label     = row["label"]
            clip_str  = str(clip_path)

            if clip_str in done_set:
                total_skip += 1
                continue

            out_npy = PROCESSED_V2 / label / (clip_path.stem + ".npy")
            if not args.no_resume and out_npy.exists():
                total_skip += 1
                done_set.add(clip_str)
                continue

            if not clip_path.exists():
                writer.writerow({
                    "clip_path": clip_str, "label": label, "npy_path": "",
                    "num_frames": 0, "feature_shape": "", "status": "failed",
                    "error_msg": "clip not found",
                })
                f.flush()
                total_fail += 1
                continue

            out_npy.parent.mkdir(parents=True, exist_ok=True)
            try:
                mat = process_clip(clip_path, pose_lm, hand_lm, mp.Image, mp.ImageFormat)
                if mat is None:
                    raise RuntimeError("no frames extracted")
                np.save(out_npy, mat)
                true_len = int(np.any(mat != 0, axis=1).sum())
                writer.writerow({
                    "clip_path":     clip_str,
                    "label":         label,
                    "npy_path":      str(out_npy),
                    "num_frames":    true_len,
                    "feature_shape": str(mat.shape),
                    "status":        "ok",
                    "error_msg":     "",
                })
                total_ok += 1
                sym = "✓"
            except Exception as e:
                writer.writerow({
                    "clip_path": clip_str, "label": label, "npy_path": "",
                    "num_frames": 0, "feature_shape": "", "status": "failed",
                    "error_msg": str(e)[:200],
                })
                total_fail += 1
                sym = "✗"
            f.flush()

            done_so_far = total_ok + total_fail
            elapsed     = time.time() - t0
            rate        = done_so_far / max(elapsed, 1)
            remaining   = (len(ok_clips) - len(done_set) - done_so_far) / max(rate, 1e-6)
            print(f"  {sym} [{i+1}/{len(ok_clips)}] {label}/{clip_path.name:<40}  "
                  f"ETA {remaining/60:.0f}min", flush=True)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  Done in {elapsed/60:.1f} min")
    print(f"  ✓ OK:      {total_ok}")
    print(f"  ✗ Failed:  {total_fail}")
    print(f"  – Skipped: {total_skip}")
    print(f"  Manifest → {MANIFEST_OUT}")
    print(f"{'='*60}")
    if total_ok > 0:
        print(f"\n  Next: python scripts/split_dataset.py --manifest {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
