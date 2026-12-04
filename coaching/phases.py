"""Split one shot into stance -> backlift -> stride -> contact -> follow-through.

Approximate, signal-based events in the world frame (torso units, y up, +x towards the bowler):

    wrists     = mean of both wrists (both hands are on the bat)
    speed      = wrist speed, torso lengths per second
    top        = highest wrist point before the fastest part of the swing (top of backlift)
    low        = lowest wrist point after the top, within 0.3 s of the fastest swing (lowest bat point)
    contact    = fastest wrist frame within 0.1 s of the lowest bat point
    backlift   = starts when the wrists have risen 20 % of the way from stance height to the top
    stride     = front ankle forward travel; starts at 10 % and lands at 90 % of its travel by contact

Phases are made consecutive by clamping, and any fallback is recorded in `notes`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from coaching.pose import L_WRIST, R_WRIST, Pose, sides

PHASES = ["stance", "backlift", "stride", "contact", "follow_through"]


@dataclass
class Phases:
    events: dict[str, int]                  # frame index of each event
    spans: dict[str, tuple[int, int]]       # phase -> (first, last) frame, inclusive
    signals: dict[str, list[float]]         # for plotting/debugging
    notes: list[str] = field(default_factory=list)
    stride_found: bool = True               # False when no front-foot stride/landing was detected

    def to_dict(self, fps: float, offset: int = 0) -> dict:
        """Frames are video frame numbers (analysis index + offset)."""
        o = offset
        return {"events": {k: {"frame": v + o, "time_s": round((v + o) / fps, 3)} for k, v in self.events.items()},
                "phases": {k: {"start": a + o, "end": b + o, "start_s": round((a + o) / fps, 3),
                               "end_s": round((b + o) / fps, 3)} for k, (a, b) in self.spans.items()},
                "notes": self.notes}


def _interp_nan(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.zeros_like(x) if not ok.any() else np.where(ok, x, x[ok][0])
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def detect(pose: Pose, batter: str = "right") -> Phases:
    n, fps, w = pose.n, pose.fps, pose.world
    notes: list[str] = []
    if n < 10:
        raise ValueError(f"clip too short for phase detection ({n} frames)")

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # frames with neither wrist -> NaN, handled below
        wrists = np.nanmean(np.stack([w[:, L_WRIST], w[:, R_WRIST]]), axis=0)  # (N, 2)
    if np.isfinite(wrists).all(axis=1).mean() < 0.5:
        notes.append("Wrists missing in more than half the frames: phase timing is unreliable.")
    wx, wy = _interp_nan(wrists[:, 0]), _interp_nan(wrists[:, 1])
    speed = np.hypot(np.gradient(wx), np.gradient(wy)) * fps

    lo, hi = int(0.1 * n), max(int(0.95 * n), int(0.1 * n) + 1)
    peak = lo + int(np.argmax(speed[lo:hi]))
    top = int(np.argmax(wy[:peak + 1]))
    if top <= 1:
        notes.append("No clear backlift before the fastest swing: the top of the backlift is a guess.")
    end_low = min(n - 1, peak + int(0.3 * fps))
    low = top + int(np.argmin(wy[top:end_low + 1])) if end_low > top else peak
    r = max(1, int(round(0.1 * fps)))
    a, b = max(top, low - r), min(n - 1, low + r)
    contact = a + int(np.argmax(speed[a:b + 1]))

    k = max(3, int(0.2 * fps))
    h_stance = float(np.median(wy[:k]))
    rise = h_stance + 0.2 * (wy[top] - h_stance)
    below = np.flatnonzero(wy[:top + 1] <= rise)
    backlift_start = int(below[-1]) if len(below) else 0
    if wy[top] - h_stance < 0.1:
        notes.append("The hands barely rise above the stance position: backlift start is approximate.")

    front, _ = sides(batter)
    ax = _interp_nan(w[:, front.ankle, 0])
    travel = ax - float(np.median(ax[:k]))
    total = float(np.max(travel[:contact + 1])) if contact > 0 else 0.0
    if total < 0.2:
        notes.append(f"No clear front-foot stride found (front ankle moved {total:.2f} torso lengths "
                     "by contact).")
        stride_start = foot_land = backlift_start
        stride_found = False
    else:
        stride_found = True
        stride_start = int(np.flatnonzero(travel >= 0.1 * total)[0])
        foot_land = int(np.flatnonzero(travel >= 0.9 * total)[0])

    # Consecutive phases. A stride that starts during the backlift is common; clamp and note it.
    bl = backlift_start
    ss = max(stride_start, bl)
    fl = min(max(foot_land, ss), contact)
    if stride_start < backlift_start:
        notes.append("The stride starts before the backlift; the phases are clamped to be consecutive.")
    if foot_land > contact:
        notes.append("The front foot lands after the detected contact frame.")
    spans = {
        "stance": (0, max(0, bl - 1)),
        "backlift": (bl, max(bl, ss - 1)),
        "stride": (ss, fl),
        "contact": (fl, contact),
        "follow_through": (min(contact + 1, n - 1), n - 1),
    }
    events = {"backlift_start": bl, "backlift_top": top, "stride_start": stride_start,
              "foot_land": foot_land, "lowest_bat_point": low, "contact": contact, "end": n - 1}
    signals = {"wrist_height": wy.round(4).tolist(), "wrist_speed": speed.round(4).tolist(),
               "front_ankle_travel": travel.round(4).tolist()}
    return Phases(events, spans, signals, notes, stride_found)
