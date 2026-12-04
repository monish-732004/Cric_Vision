"""Per-clip technique measurements.

Every metric uses the world frame from pose.py: 2D, torso-length units, y up, +x towards the bowler.
Angles are in degrees. A metric is None when its landmarks aren't visible at the frames it needs,
and the reason is recorded in `missing`.

The definitions are engineering choices for the MVP and still need a coach to confirm them:

head_vertical_movement   range of nose height from backlift start to contact (torso lengths).
                         Vertical only, because the head is expected to travel forward with the stride.
head_total_movement      largest distance of the nose from its backlift-start position, same window.
head_over_front_knee     nose x minus front knee x at contact; > 0 means the head is ahead of
                         (towards the bowler from) the front knee.
front_knee_angle         hip-knee-ankle angle of the front leg at contact; 180 = straight.
front_elbow_height       front elbow height minus front wrist height at contact; > 0 = elbow above the hands.
stride_length            furthest forward travel of the front ankle from its stance position, up to contact.
finish_balance           mean standard deviation of the mid-hip and mid-shoulder positions over the last
                         0.3 s; lower = steadier.
"""
from __future__ import annotations

import sys

import numpy as np

from coaching import BASE_DIR
from coaching.phases import Phases
from coaching.pose import L_HIP, L_SHOULDER, NOSE, R_HIP, R_SHOULDER, Pose, sides

sys.path.insert(0, str(BASE_DIR))
from src.preprocessing.feature_engineer import FeatureEngineer  # noqa: E402

UNITS = {
    "head_vertical_movement": "torso lengths",
    "head_total_movement": "torso lengths",
    "head_over_front_knee": "torso lengths",
    "front_knee_angle": "degrees",
    "front_elbow_height": "torso lengths",
    "stride_length": "torso lengths",
    "finish_balance": "torso lengths",
}


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Interior angle at b in degrees (0–180). Reuses FeatureEngineer.compute_angle."""
    return FeatureEngineer.compute_angle(np.asarray(a, float), np.asarray(b, float), np.asarray(c, float))


def _at(w: np.ndarray, frame: int, joints: list[int], search: int = 2) -> int | None:
    """Nearest frame to `frame` (within `search`) where all `joints` are finite."""
    for d in range(search + 1):
        for f in (frame - d, frame + d):
            if 0 <= f < len(w) and np.isfinite(w[f, joints]).all():
                return f
    return None


def compute(pose: Pose, phases: Phases, batter: str = "right") -> tuple[dict[str, float | None], dict[str, str]]:
    w, fps = pose.world, pose.fps
    front, _ = sides(batter)
    ev = phases.events
    contact, bl = ev["contact"], ev["backlift_start"]
    out: dict[str, float | None] = {}
    missing: dict[str, str] = {}

    def need(name: str, frame: int, joints: list[int]) -> int | None:
        f = _at(w, frame, joints)
        if f is None:
            out[name] = None
            missing[name] = f"landmarks {joints} not visible near frame {frame}"
        return f

    nose = w[bl:contact + 1, NOSE]
    nose = nose[np.isfinite(nose).all(axis=1)]
    if contact > bl and len(nose) >= max(2, 0.5 * (contact - bl + 1)):
        out["head_vertical_movement"] = float(nose[:, 1].max() - nose[:, 1].min())
        out["head_total_movement"] = float(np.linalg.norm(nose - nose[0], axis=1).max())
    else:
        for m in ("head_vertical_movement", "head_total_movement"):
            out[m] = None
            missing[m] = "nose not visible for most of backlift-to-contact"

    f = need("head_over_front_knee", contact, [NOSE, front.knee])
    if f is not None:
        out["head_over_front_knee"] = float(w[f, NOSE, 0] - w[f, front.knee, 0])

    f = need("front_knee_angle", contact, [front.hip, front.knee, front.ankle])
    if f is not None:
        out["front_knee_angle"] = angle(w[f, front.hip], w[f, front.knee], w[f, front.ankle])

    f = need("front_elbow_height", contact, [front.elbow, front.wrist])
    if f is not None:
        out["front_elbow_height"] = float(w[f, front.elbow, 1] - w[f, front.wrist, 1])

    k = max(3, int(0.2 * fps))
    stance_ankle = w[:k, front.ankle, 0]
    reach = w[:contact + 1, front.ankle, 0]
    if np.isfinite(stance_ankle).any() and np.isfinite(reach).any():
        out["stride_length"] = float(np.nanmax(reach) - np.nanmedian(stance_ankle))
    else:
        out["stride_length"] = None
        missing["stride_length"] = "front ankle not visible in the stance or before contact"

    tail = w[-max(5, int(round(0.3 * fps))):]
    hip = (tail[:, L_HIP] + tail[:, R_HIP]) / 2
    sh = (tail[:, L_SHOULDER] + tail[:, R_SHOULDER]) / 2
    ok = np.isfinite(hip).all(axis=1) & np.isfinite(sh).all(axis=1)
    if ok.sum() >= 3:
        out["finish_balance"] = float((hip[ok].std(axis=0).mean() + sh[ok].std(axis=0).mean()) / 2)
    else:
        out["finish_balance"] = None
        missing["finish_balance"] = "hips/shoulders not visible in the last frames"
    return out, missing


# ── Proposed metrics (inactive shots and proposed checks) ───────────────────────────────────────
# Side-on metrics for shots and checks that are NOT active yet (docs/proposed_metrics.md). They are kept
# out of UNITS on purpose: UNITS is what reports, weekly summaries and progress charts show to players, and
# a shot can only be activated once a coach has approved its checks and its metrics have moved into UNITS.
# Front-on metrics (head_lateral_offset, back_foot_across, hip_shoulder_separation) are not built yet;
# they need the front-on camera mode (docs/camera_modes.md).

L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32      # MediaPipe heel and foot index (toe) landmarks

PROPOSED_UNITS = {
    "trigger_movement": "torso lengths",
    "stride_onset_to_contact": "seconds",
    "stride_land_to_contact": "seconds",
    "downswing_duration": "seconds",
    "head_forward_of_base": "torso lengths",
    "head_forward_travel": "torso lengths",
    "back_foot_travel": "torso lengths",
    "head_over_back_foot": "torso lengths",
    "lead_elbow_angle": "degrees",
    "lead_elbow_extension": "degrees",
    "hands_ahead_of_front_knee": "torso lengths",
    "advance_distance": "torso lengths",
    "contact_behind_body": "torso lengths",
}


def compute_proposed(pose: Pose, phases: Phases, batter: str = "right") -> tuple[dict[str, float | None], dict[str, str]]:
    """Proposed side-on metrics. Same frame and units as compute(); None plus a reason when not measurable.

    trigger_movement          largest along-the-pitch movement of either ankle after the first 0.2 s and
                              before the backlift or stride starts (a trigger or preparatory step). Side-on
                              sees the back/forward part only, not "across".
    stride_onset_to_contact   seconds from the start of the front-foot stride to contact (None without a stride).
    stride_land_to_contact    seconds from the front foot landing (90 % of its travel) to contact.
    downswing_duration        seconds from the top of the backlift to contact.
    head_forward_of_base      nose x minus the midpoint of the back toe and the front heel at contact
                              (the "centre base point" of Taliep 2008); > 0 = head towards the bowler.
    head_forward_travel       nose x at contact minus nose x at backlift start; < 0 = head went back.
    back_foot_travel          how far the back ankle moved back towards the stumps from its stance position,
                              up to contact (>= 0).
    head_over_back_foot       nose x minus back ankle x at contact; ~0 = head over the back foot.
    lead_elbow_angle          front shoulder-elbow-wrist angle at contact; 180 = straight front arm.
    lead_elbow_extension      lead elbow angle at contact minus its smallest value from the top of the backlift
                              to contact (the definition in Peploe et al. 2019, in 2D).
    hands_ahead_of_front_knee mean wrist x minus front knee x at contact (stand-in for "bat ahead of the front
                              knee", Peploe 2016 ch. 9).
    advance_distance          mid-hip x at contact minus mid-hip x in the stance (forward travel down the pitch).
    contact_behind_body       front wrist x minus back hip x at contact; < 0 = played beside or behind the body.
    """
    w, fps = pose.world, pose.fps
    front, back = sides(batter)
    front_heel, back_toe = (L_HEEL, R_TOE) if batter == "right" else (R_HEEL, L_TOE)
    ev = phases.events
    contact, bl, top = ev["contact"], ev["backlift_start"], ev["backlift_top"]
    k = max(3, int(0.2 * fps))
    out: dict[str, float | None] = {}
    missing: dict[str, str] = {}

    def none(name: str, why: str) -> None:
        out[name] = None
        missing[name] = why

    def need(name: str, frame: int, joints: list[int]) -> int | None:
        f = _at(w, frame, joints)
        if f is None:
            none(name, f"landmarks {joints} not visible near frame {frame}")
        return f

    # Trigger: before the first big movement (backlift or stride), after the stance baseline window.
    end = min(bl, ev["stride_start"])
    if end <= k:
        none("trigger_movement", "the clip starts too close to the first movement; start filming earlier")
    else:
        moves = []
        for ankle in (front.ankle, back.ankle):
            base = w[:k, ankle, 0]
            seg = w[k:end + 1, ankle, 0]
            if np.isfinite(base).any() and np.isfinite(seg).any():
                moves.append(float(np.nanmax(np.abs(seg - np.nanmedian(base)))))
        if moves:
            out["trigger_movement"] = max(moves)
        else:
            none("trigger_movement", "ankles not visible in the stance")

    if phases.stride_found:
        out["stride_onset_to_contact"] = (contact - ev["stride_start"]) / fps
        out["stride_land_to_contact"] = (contact - ev["foot_land"]) / fps
    else:
        for m in ("stride_onset_to_contact", "stride_land_to_contact"):
            none(m, "no front-foot stride detected")

    if contact > top:
        out["downswing_duration"] = (contact - top) / fps
    else:
        none("downswing_duration", "top of the backlift not found before contact")

    f = need("head_forward_of_base", contact, [NOSE, back_toe, front_heel])
    if f is not None:
        out["head_forward_of_base"] = float(w[f, NOSE, 0] - (w[f, back_toe, 0] + w[f, front_heel, 0]) / 2)

    f0, f1 = _at(w, bl, [NOSE]), _at(w, contact, [NOSE])
    if f0 is None or f1 is None:
        none("head_forward_travel", "nose not visible at backlift start or contact")
    else:
        out["head_forward_travel"] = float(w[f1, NOSE, 0] - w[f0, NOSE, 0])

    base = w[:k, back.ankle, 0]
    reach = w[:contact + 1, back.ankle, 0]
    if np.isfinite(base).any() and np.isfinite(reach).any():
        out["back_foot_travel"] = max(0.0, float(np.nanmedian(base) - np.nanmin(reach)))
    else:
        none("back_foot_travel", "back ankle not visible in the stance or before contact")

    f = need("head_over_back_foot", contact, [NOSE, back.ankle])
    if f is not None:
        out["head_over_back_foot"] = float(w[f, NOSE, 0] - w[f, back.ankle, 0])

    arm = [front.shoulder, front.elbow, front.wrist]
    f = need("lead_elbow_angle", contact, arm)
    if f is not None:
        out["lead_elbow_angle"] = angle(*(w[f, j] for j in arm))
        frames = [t for t in range(min(top, f), f + 1) if np.isfinite(w[t, arm]).all()]
        if f > top and len(frames) >= max(2, 0.5 * (f - top + 1)):
            out["lead_elbow_extension"] = out["lead_elbow_angle"] - min(angle(*(w[t, j] for j in arm)) for t in frames)
        else:
            none("lead_elbow_extension", "front arm not visible for most of the downswing")
    else:
        none("lead_elbow_extension", "front arm not visible at contact")

    f = _at(w, contact, [front.knee])
    wr = [j for j in (front.wrist, back.wrist) if f is not None and np.isfinite(w[f, j]).all()]
    if f is None or not wr:
        none("hands_ahead_of_front_knee", "front knee or wrists not visible at contact")
    else:
        out["hands_ahead_of_front_knee"] = float(np.mean([w[f, j, 0] for j in wr]) - w[f, front.knee, 0])

    hips = [L_HIP, R_HIP]
    stance = w[:k, hips, 0]
    ok = np.isfinite(stance).all(axis=1)
    f = need("advance_distance", contact, hips)
    if f is not None:
        if ok.any():
            out["advance_distance"] = float(w[f, hips, 0].mean() - np.median(stance[ok].mean(axis=1)))
        else:
            none("advance_distance", "hips not visible in the stance")

    f = need("contact_behind_body", contact, [front.wrist, back.hip])
    if f is not None:
        out["contact_behind_body"] = float(w[f, front.wrist, 0] - w[f, back.hip, 0])
    return out, missing
