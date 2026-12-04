""""Can't analyse" guard: decide whether a clip is fit for coaching feedback.

If any trigger fires, the report gives no corrections. It shows "Couldn't analyse this clip" with
each reason and a re-filming tip taken from docs/filming_protocol.md.

Triggers (limits in settings.yaml -> guard):
    early_contact     contact detected in the first 15 % of the clip
    no_stride         no front-foot stride / landing detected
    camera_moved      the camera zoomed, panned or cut (background tracking check in pose.py)
    person_switch     pose tracking switched between people
    low_visibility    more than 20 % of frames have no pose or low-visibility key joints
"""
from __future__ import annotations

import numpy as np

from coaching import settings
from coaching.phases import Phases
from coaching.pose import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE, R_ANKLE, R_ELBOW,
                           R_HIP, R_KNEE, R_SHOULDER, R_WRIST, Pose)

KEY_JOINTS = [NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
              L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]

# Re-filming tips, worded from docs/filming_protocol.md.
TIPS = {
    "early_contact": "Start recording in your stance, before the bowler releases the ball, and stop after the "
                     "follow-through. One shot per clip.",
    "no_stride": "Keep your whole body in frame, especially both feet, from stance to the end of the "
                 "follow-through. Film side-on, square of the crease on the off side.",
    "camera_moved": "Put the phone on a tripod or a stable surface. Don't hold it, zoom or move it during the clip.",
    "person_switch": "Make sure only the batter is in frame, with no bowler, coach or other players passing "
                     "between the camera and the batter.",
    "low_visibility": "Film the batter whole and well lit: phone at hip height, 5–10 m away, no strong backlight, "
                      "and the lens up against the netting (or clear of it) so the mesh doesn't block the view.",
}


def low_visibility_fraction(raw: np.ndarray, threshold: float) -> float:
    """Share of video frames with no pose, or whose key joints average visibility below threshold."""
    vis = raw[:, KEY_JOINTS, 3]
    missing = ~np.isfinite(vis).all(axis=1)
    low = np.nan_to_num(vis, nan=0.0).mean(axis=1) < threshold
    return float((missing | low).mean())


def check(pose: Pose, phases: Phases) -> list[dict]:
    """Every trigger that fired, as {"code", "reason", "tip"}. Empty list = fine to analyse."""
    g = settings()["guard"]
    total = len(pose.raw)
    out = []

    def add(code: str, reason: str) -> None:
        out.append({"code": code, "reason": reason, "tip": TIPS[code]})

    contact_video = phases.events["contact"] + pose.offset
    if contact_video < g["min_contact_fraction"] * total:
        add("early_contact", f"Contact was detected at frame {contact_video} of {total}, in the first "
                             f"{g['min_contact_fraction']:.0%} of the clip, so the clip probably starts mid-shot.")
    if not phases.stride_found:
        add("no_stride", "No front-foot stride or landing was detected.")
    if pose.meta.get("camera_warnings"):
        add("camera_moved", " ".join(pose.meta["camera_warnings"]))
    segs = pose.meta.get("person_segments", [])
    if len(segs) > 1:
        add("person_switch", f"Pose tracking switched between people {len(segs) - 1} time(s).")
    frac = low_visibility_fraction(pose.raw, g["low_visibility_threshold"])
    if frac > g["max_low_visibility_fraction"]:
        add("low_visibility", f"{frac:.0%} of frames had no pose or low-visibility joints "
                              f"(limit {g['max_low_visibility_fraction']:.0%}).")
    return out
