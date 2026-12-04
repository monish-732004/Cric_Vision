"""Proposed side-on metrics (inactive shots) on synthetic landmarks with known geometry.

Base clip: tests/coaching/synthetic.py (right-hander, torso 200 px, +x towards the bowler). Variants move
landmarks in pixel space before conversion to MediaPipe's raw format.
"""
import math

import numpy as np
import pytest

from coaching import metrics, phases
from tests.coaching import synthetic as syn

T = syn.TORSO
BACK_FOOT = [28, 30, 32]          # right ankle, heel, toe = a right-hander's back foot


def run(raw, batter="right"):
    pose = syn.pose_from(raw)
    ph = phases.detect(pose, batter)
    return metrics.compute_proposed(pose, ph, batter)[0], ph


def shift_x(raw, joints, frames, dx_px):
    """Move `joints` by dx_px (image pixels, +x = towards the bowler) over `frames`; later frames keep the shift."""
    raw = raw.copy()
    a, b = frames
    for t in range(len(raw)):
        s = dx_px * float(np.clip((t - a) / max(1, b - a), 0, 1))
        raw[t, joints, 0] += s / syn.W
    return raw


def elbow_angle(wy):
    """Front (left) arm in synthetic.build at wrist height wy: shoulder (500,700), elbow (540,wy+50), wrist (560,wy)."""
    s, e, w = np.array([500, 700.0]), np.array([540, wy + 50.0]), np.array([560, wy])
    a, c = s - e, w - e
    return math.degrees(math.acos(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c))))


def wrist_y(t):
    if t < 10:
        return 450
    if t < 20:
        return 450 + 300 * (t - 10) / 10
    if t <= 30:
        return 750 - 400 * ((t - 20) / 10) ** 2
    return 350 + 250 * (t - 30) / 20 if t < 50 else 600


def test_known_values_on_base_clip():
    m, ph = run(syn.build())
    assert m["head_forward_of_base"] == pytest.approx((520 - (450 + 710) / 2) / T, abs=0.02)   # -0.30
    assert m["head_over_back_foot"] == pytest.approx((520 - 450) / T, abs=0.02)                # 0.35
    assert m["hands_ahead_of_front_knee"] == pytest.approx((560 - 600) / T, abs=0.02)          # -0.20
    assert m["contact_behind_body"] == pytest.approx((560 - 500) / T, abs=0.02)                # 0.30
    assert m["head_forward_travel"] == pytest.approx(0.0, abs=0.01)
    assert m["back_foot_travel"] == pytest.approx(0.0, abs=0.01)
    assert m["advance_distance"] == pytest.approx(0.0, abs=0.01)
    assert m["trigger_movement"] < 0.05                     # nobody moved before the stride
    ev = ph.events
    assert m["stride_onset_to_contact"] == pytest.approx((ev["contact"] - ev["stride_start"]) / syn.FPS)
    assert m["stride_land_to_contact"] == pytest.approx((ev["contact"] - ev["foot_land"]) / syn.FPS)
    assert m["downswing_duration"] == pytest.approx((ev["contact"] - ev["backlift_top"]) / syn.FPS)
    # stride starts ~frame 13, lands ~21-22, contact 26-31 at 30 fps
    assert 0.3 <= m["stride_onset_to_contact"] <= 0.65
    assert 0.1 <= m["stride_land_to_contact"] <= 0.35


def test_lead_elbow_angle_and_extension():
    m, ph = run(syn.build())
    c, top = ph.events["contact"], ph.events["backlift_top"]
    assert m["lead_elbow_angle"] == pytest.approx(elbow_angle(wrist_y(c)), abs=2.0)
    expected_ext = elbow_angle(wrist_y(c)) - min(elbow_angle(wrist_y(t)) for t in range(top, c + 1))
    assert m["lead_elbow_extension"] == pytest.approx(expected_ext, abs=3.0)
    assert m["lead_elbow_extension"] >= 0


def test_trigger_step_back_is_measured():
    raw = shift_x(syn.build(), BACK_FOOT, (7, 9), -40)       # back foot steps 40 px (0.2 torso) back before the backlift
    m, ph = run(raw)
    assert min(ph.events["backlift_start"], ph.events["stride_start"]) > 9
    assert m["trigger_movement"] == pytest.approx(0.20, abs=0.03)


def test_back_foot_shot_moves_back_and_head_goes_back():
    raw = shift_x(syn.build(), BACK_FOOT, (14, 22), -100)    # back foot 0.5 torso back towards the stumps
    raw = shift_x(raw, [0, 7, 8], (12, 24), -60)             # head (nose, ears) 0.3 torso back
    m, _ = run(raw)
    assert m["back_foot_travel"] == pytest.approx(0.50, abs=0.03)
    assert m["head_forward_travel"] == pytest.approx(-0.30, abs=0.03)
    assert m["head_over_back_foot"] == pytest.approx((460 - 350) / T, abs=0.03)


def test_advance_down_the_pitch():
    raw = shift_x(syn.build(), list(range(33)), (8, 24), 100)   # whole body 0.5 torso towards the bowler
    m, _ = run(raw)
    assert m["advance_distance"] == pytest.approx(0.50, abs=0.03)


def test_mirrored_clip_gives_same_values():
    a, _ = run(syn.build())
    b, _ = run(syn.build(mirror=True))
    for k in a:
        assert b[k] == pytest.approx(a[k], abs=1e-6), k


def test_left_hander_uses_the_other_side():
    # A left-hander's front side is the right side of the body: swap left/right landmark pairs.
    raw = syn.build()
    pairs = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32), (7, 8)]
    swapped = raw.copy()
    for l, r in pairs:
        swapped[:, [l, r]] = raw[:, [r, l]]
    a, _ = run(raw, "right")
    b, _ = run(swapped, "left")
    for k in a:
        assert b[k] == pytest.approx(a[k], abs=1e-6), k


def test_missing_landmarks_give_none_with_a_reason():
    raw = syn.build()
    raw[:, [29, 30, 31, 32], 3] = 0.1       # heels and toes never visible
    pose = syn.pose_from(raw)
    ph = phases.detect(pose, "right")
    m, missing = metrics.compute_proposed(pose, ph, "right")
    assert m["head_forward_of_base"] is None and "head_forward_of_base" in missing
    assert m["head_over_back_foot"] is not None             # uses the ankle, not the heel/toe


def test_no_stride_gives_no_stride_timing():
    m, ph = run(syn.build(stride=False))
    assert not ph.stride_found
    assert m["stride_onset_to_contact"] is None and m["stride_land_to_contact"] is None


def test_proposed_metrics_stay_out_of_player_facing_units():
    assert not set(metrics.PROPOSED_UNITS) & set(metrics.UNITS)
    assert set(metrics.compute_proposed.__doc__.split()) >= set(metrics.PROPOSED_UNITS)
