"""Pose extraction, raw landmark storage, cleaning and body normalisation.

Raw output: MediaPipe Pose on every frame, saved as (N, 33, 4) float32 = (x, y, z, visibility) in
MediaPipe's normalised image units. Frames with no detection are NaN. This file is never modified
afterwards, so any later processing can be redone from it.

Cleaned and normalised output (all 2D, used by phases and metrics):
- Coordinates are converted to pixels before anything else. MediaPipe x and y are scaled by the
  image width and height separately, so angles computed in normalised units are distorted on
  16:9 video.
- Landmarks with visibility < 0.5 count as missing. Gaps up to MAX_GAP_S are filled by linear
  interpolation; longer gaps stay missing (NaN) so metrics can report "not measurable".
- Savitzky–Golay smoothing on each valid run.
- World frame: origin = mid-hip in the stance (median of the first frames), y up, units = torso
  length (median mid-shoulder to mid-hip distance over the clip; one scale for the whole clip).
  x is flipped if needed so that +x points towards the bowler.
- Body frame: the same, but with a per-frame mid-hip origin.

z (depth) is kept in the raw file but not used: from one side-on camera it is not reliable.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from coaching import BASE_DIR, pose_model_path

LANDMARK_DIR = BASE_DIR / "data" / "coaching" / "landmarks"
VIS_THRESHOLD = 0.5
MAX_GAP_S = 0.2
SMOOTH_S = 0.2
CACHE_VERSION = 2   # bump when the saved metadata changes; the raw landmarks are then re-extracted

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28


@dataclass
class Side:
    """Landmark indices for the batter's front (leading) and back side."""
    shoulder: int
    elbow: int
    wrist: int
    hip: int
    knee: int
    ankle: int


def sides(batter: str) -> tuple[Side, Side]:
    """(front, back). A right-hander's front side is the left side of the body."""
    left = Side(L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE)
    right = Side(R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE)
    if batter == "right":
        return left, right
    if batter == "left":
        return right, left
    raise ValueError("batter must be 'right' or 'left'")


@dataclass
class Pose:
    raw: np.ndarray            # (N, 33, 4) as saved
    fps: float
    width: int
    height: int
    pixels: np.ndarray         # (M, 33, 2) cleaned, smoothed, pixel units (image coords, y down); M <= N
    valid: np.ndarray          # (N, 33) landmark usable after cleaning
    filled: np.ndarray         # (N, 33) value came from gap filling
    world: np.ndarray          # (N, 33, 2) torso units, origin stance mid-hip, y up, +x towards bowler
    body: np.ndarray           # (N, 33, 2) same, per-frame mid-hip origin
    torso_px: float
    forward_sign: int          # +1 if the bowler is towards +x in the image, else -1
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    offset: int = 0            # video frame number of pixels[0] (frames before a person switch are trimmed)

    @property
    def n(self) -> int:
        """Frames used for analysis (after trimming); raw keeps every video frame."""
        return len(self.world)


# ── Extraction ──────────────────────────────────────────────────────────────────────

def landmark_path(video: Path, model: str | None = None) -> Path:
    """One raw-landmark file per (video, pose model)."""
    key = hashlib.sha1(str(video.resolve()).encode("utf-8")).hexdigest()[:8]
    model_tag = pose_model_path(model).stem.replace("pose_landmarker_", "")
    return LANDMARK_DIR / f"{video.stem}_{key}_{model_tag}.npy"


def extract_raw(video: str | Path, model: str | None = None, reuse: bool = True) -> tuple[np.ndarray, dict]:
    """Run MediaPipe Pose on every frame. Saves and returns raw (N, 33, 4) landmarks plus metadata.

    model: lite | full | heavy (default from settings.yaml).
    """
    video = Path(video)
    model_path = pose_model_path(model)
    out = landmark_path(video, model)
    meta_path = out.with_suffix(".json")
    stat = video.stat()
    if reuse and out.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("video_size") == stat.st_size and meta.get("video_mtime") == stat.st_mtime \
                and meta.get("model") == Path(model_path).name and meta.get("version") == CACHE_VERSION:
            return np.load(out), meta

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    opts = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5, min_tracking_confidence=0.5,
    )
    rows, motion, prev = [], [], None
    t0 = time.perf_counter()
    with PoseLandmarker.create_from_options(opts) as landmarker:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                              int(round(i * 1000 / fps)))
            lms = None
            if res.pose_landmarks:
                lms = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks[0]])
                rows.append(lms)
            else:
                rows.append(np.full((33, 4), np.nan))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion.append(_frame_motion(prev, gray, lms) if prev is not None else None)
            prev = gray
            i += 1
    cap.release()
    elapsed = time.perf_counter() - t0
    if not rows:
        raise RuntimeError(f"no frames could be read from {video}")
    raw = np.asarray(rows, dtype=np.float32)
    meta = {"video": str(video.resolve()), "video_size": stat.st_size, "video_mtime": stat.st_mtime,
            "fps": fps, "width": width, "height": height, "n_frames": len(raw),
            "model": Path(model_path).name, "camera_motion": motion, "version": CACHE_VERSION,
            "seconds_per_frame": elapsed / len(rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, raw)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return raw, meta


# ── Cleaning ────────────────────────────────────────────────────────────────────────

def _fill_short_gaps(signal: np.ndarray, missing: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate interior gaps of at most max_gap frames. Returns (signal, filled_mask)."""
    out = signal.copy()
    out[missing] = np.nan
    filled = np.zeros(len(signal), dtype=bool)
    idx = np.flatnonzero(~missing)
    if len(idx) < 2:
        return out, filled
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            out[a + 1:b] = np.linspace(out[a], out[b], gap + 2)[1:-1]
            filled[a + 1:b] = True
    return out, filled


def _smooth_runs(signal: np.ndarray, window: int) -> np.ndarray:
    from scipy.signal import savgol_filter
    out = signal.copy()
    ok = np.isfinite(signal)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        n = stop - start
        w = min(window, n if n % 2 else n - 1)
        if w >= 5:
            out[start:stop] = savgol_filter(signal[start:stop], w, 2)
    return out


def _frame_motion(prev: np.ndarray, gray: np.ndarray, lms: np.ndarray | None) -> dict | None:
    """Background motion between two frames: zoom factor and pan (pixels), or None if tracking failed.

    Points on the batter (inside the padded pose bounding box) are excluded, so only the
    background, which should be still on a tripod, is measured.
    """
    h, w = gray.shape
    scale = 480 / w if w > 480 else 1.0
    a = cv2.resize(prev, None, fx=scale, fy=scale) if scale != 1 else prev
    b = cv2.resize(gray, None, fx=scale, fy=scale) if scale != 1 else gray
    mask = np.full(a.shape, 255, np.uint8)
    if lms is not None and np.isfinite(lms[:, :2]).all():
        x0, y0 = np.clip(lms[:, :2].min(0) - 0.08, 0, 1)
        x1, y1 = np.clip(lms[:, :2].max(0) + 0.08, 0, 1)
        mask[int(y0 * a.shape[0]):int(y1 * a.shape[0]) + 1, int(x0 * a.shape[1]):int(x1 * a.shape[1]) + 1] = 0
    pts = cv2.goodFeaturesToTrack(a, 200, 0.01, 8, mask=mask)
    if pts is None or len(pts) < 12:
        return None
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
    good = st.ravel() == 1
    if good.sum() < 12:
        return None
    m, inl = cv2.estimateAffinePartial2D(pts[good], nxt[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if m is None or inl is None or inl.sum() < 10:
        return None
    # Pan = movement of the image centre, so a zoom about the centre is not counted as a pan.
    c = np.array([a.shape[1] / 2, a.shape[0] / 2])
    shift = m[:, :2] @ c + m[:, 2] - c
    return {"zoom": float(np.hypot(m[0, 0], m[1, 0])), "dx": float(shift[0] / scale), "dy": float(shift[1] / scale)}


def camera_check(motion: list, width: int) -> list[str]:
    """Warnings if the camera zoomed, panned or cut. A tripod camera should give zoom ~1, pan ~0."""
    steps = [m for m in motion[1:]]
    if not steps:
        return []
    failed = [i + 1 for i, m in enumerate(steps) if m is None]
    ok = [m for m in steps if m is not None]
    out = []
    if ok:
        zoom = float(np.prod([m["zoom"] for m in ok]))
        pan = float(np.hypot(sum(m["dx"] for m in ok), sum(m["dy"] for m in ok)))
        if abs(zoom - 1) > 0.05:
            out.append(f"The camera zoomed during the clip ({zoom:.2f}x overall). Measurements assume a fixed "
                       "camera, so they are not reliable for this clip.")
        if pan > 0.03 * width:
            out.append(f"The camera moved or panned during the clip ({pan:.0f} px overall). Use a tripod; "
                       "measurements are not reliable for this clip.")
    if len(failed) > 0.2 * len(steps):
        out.append(f"Background tracking failed in {len(failed)} of {len(steps)} frames (possible cut, edit or "
                   "very fast camera movement).")
    return out


SWITCH_TORSOS = 0.8   # mid-hip jump between consecutive detections that means a different person


def person_segments(px: np.ndarray) -> list[tuple[int, int]]:
    """Split the detected frames wherever the tracked person changes.

    MediaPipe tracks one person; if someone else (e.g. the bowler) is picked up instead, the hips
    jump by much more than a batter can move between frames. Returns (first, last) frame spans.
    """
    hip = (px[:, L_HIP] + px[:, R_HIP]) / 2
    sh = (px[:, L_SHOULDER] + px[:, R_SHOULDER]) / 2
    torso = np.linalg.norm(sh - hip, axis=1)
    det = np.flatnonzero(np.isfinite(hip).all(axis=1) & np.isfinite(torso) & (torso > 1))
    if len(det) == 0:
        return []
    segs, start = [], det[0]
    for a, b in zip(det[:-1], det[1:]):
        scale = max(torso[a], torso[b])
        if np.linalg.norm(hip[b] - hip[a]) > SWITCH_TORSOS * scale or not 0.67 < torso[b] / torso[a] < 1.5:
            segs.append((int(start), int(a)))
            start = b
    segs.append((int(start), int(det[-1])))
    return segs


def clean(raw: np.ndarray, meta: dict, batter: str = "right") -> Pose:
    fps, w, h = float(meta["fps"]), int(meta["width"]), int(meta["height"])
    n = len(raw)
    px = np.stack([raw[..., 0] * w, raw[..., 1] * h], axis=-1).astype(np.float64)
    missing = ~np.isfinite(raw[..., 0]) | ~(np.nan_to_num(raw[..., 3]) >= VIS_THRESHOLD)

    # Keep only the longest single-person segment; never fill gaps across a change of person.
    warnings = []
    segs = person_segments(px)
    if len(segs) > 1:
        keep = max(segs, key=lambda s: (s[1] - s[0], s[0]))
        dropped = [s for s in segs if s != keep]
        warnings.append(f"Pose tracking switched between people {len(segs) - 1} time(s); only frames "
                        f"{keep[0]}–{keep[1]} are used (dropped {dropped}). Re-film with only the batter in frame.")
        outside = np.ones(n, dtype=bool)
        outside[keep[0]:keep[1] + 1] = False
        missing[outside] = True
    else:
        keep = segs[0] if segs else (0, n - 1)
    max_gap = max(1, int(round(MAX_GAP_S * fps)))
    window = max(5, int(round(SMOOTH_S * fps)) | 1)

    pixels = np.full((n, 33, 2), np.nan)
    filled = np.zeros((n, 33), dtype=bool)
    for j in range(33):
        for c in range(2):
            sig, f = _fill_short_gaps(px[:, j, c], missing[:, j], max_gap)
            pixels[:, j, c] = _smooth_runs(sig, window)
            filled[:, j] |= f
    # Trim to the kept single-person window; `offset` maps back to video frame numbers.
    offset = keep[0]
    pixels, filled = pixels[keep[0]:keep[1] + 1], filled[keep[0]:keep[1] + 1]
    valid = np.isfinite(pixels).all(axis=-1)
    if len(pixels) < 10:
        raise RuntimeError(f"only {len(pixels)} usable frames of one person; re-film with only the batter in frame")

    detected = np.isfinite(raw[:, 0, 0]).mean()
    if detected < 0.8:
        warnings.append(f"Pose found in only {detected:.0%} of frames.")
    camera = camera_check(meta.get("camera_motion", []), w)
    warnings += camera

    # Image coords -> y up, then torso-length units.
    up = pixels * np.array([1.0, -1.0])
    mid_hip = (up[:, L_HIP] + up[:, R_HIP]) / 2
    mid_sh = (up[:, L_SHOULDER] + up[:, R_SHOULDER]) / 2
    torso = np.linalg.norm(mid_sh - mid_hip, axis=1)
    if not np.isfinite(torso).any():
        raise RuntimeError("hips and shoulders were never visible together; cannot normalise the body")
    torso_px = float(np.nanmedian(torso))

    stance_hip = np.nanmedian(mid_hip[:max(3, int(0.2 * fps))], axis=0)
    if not np.isfinite(stance_hip).all():
        stance_hip = np.nanmedian(mid_hip, axis=0)
    world = (up - stance_hip) / torso_px
    body = (up - mid_hip[:, None, :]) / torso_px

    forward_sign, why = facing(world, fps, batter)
    warnings += why
    world[..., 0] *= forward_sign
    body[..., 0] *= forward_sign

    meta = {k: v for k, v in meta.items() if k != "camera_motion"}
    meta.update(detected_fraction=float(detected), filled_fraction=float(filled.mean()), camera_warnings=camera,
                person_segments=segs, used_frames=list(keep),
                batter=batter, torso_px=torso_px)
    return Pose(raw, fps, w, h, pixels, valid, filled, world, body, torso_px, forward_sign, warnings, meta, offset)


def facing(world: np.ndarray, fps: float, batter: str) -> tuple[int, list[str]]:
    """Which image direction is towards the bowler: +1 = +x, -1 = -x.

    Two independent cues: (1) in the stance the batter looks at the bowler, so the nose is ahead of
    the ears; (2) a front-foot stride moves the front ankle towards the bowler.
    """
    front, _ = sides(batter)
    k = max(3, int(0.3 * fps))
    ears = (world[:, L_EAR, 0] + world[:, R_EAR, 0]) / 2
    look = np.nanmedian((world[:k, NOSE, 0] - ears[:k]))
    ankle = world[:, front.ankle, 0]
    finite = np.flatnonzero(np.isfinite(ankle))
    stride = ankle[finite[-1]] - np.nanmedian(ankle[:k]) if len(finite) else np.nan
    cues = [np.sign(v) for v in (look, stride) if np.isfinite(v) and abs(v) > 0.05]
    warnings = []
    if not cues:
        warnings.append("Could not tell which way the batter faces; assumed the bowler is to the right of the frame.")
        return 1, warnings
    if len(cues) == 2 and cues[0] != cues[1]:
        warnings.append("Head direction and stride direction disagree: check the batter handedness setting "
                        "and the camera angle. Using the stride direction.")
        return int(cues[1]), warnings
    return int(cues[-1]), warnings


def load(video: str | Path, batter: str = "right", model: str | None = None) -> Pose:
    raw, meta = extract_raw(video, model)
    pose = clean(raw, meta, batter)
    pose.meta["landmark_file"] = str(landmark_path(Path(video), model))
    return pose
