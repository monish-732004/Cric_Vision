"""Metrics on synthetic landmarks with known geometry."""
import math

import numpy as np
import pytest

from coaching import metrics, phases
from tests.coaching import synthetic as syn


def run(raw):
    pose = syn.pose_from(raw)
    ph = phases.detect(pose, "right")
    return metrics.compute(pose, ph, "right")[0], ph


def knee_angle(hip, knee, ankle):
    a, c = hip - knee, ankle - knee
    return math.degrees(math.acos(np.dot(a, c) / (np.linalg.norm(a) * np.linalg.norm(c))))


def test_angle_helper():
    assert metrics.angle([1, 0], [0, 0], [0, 1]) == pytest.approx(90.0)
    assert metrics.angle([1, 0], [0, 0], [-1, 0]) == pytest.approx(180.0)
    assert metrics.angle([1, 0], [0, 0], [1, 1]) == pytest.approx(45.0)


@pytest.mark.parametrize("knee", [(600.0, 300.0), (680.0, 330.0), (560.0, 260.0)])
def test_front_knee_angle(knee):
    m, _ = run(syn.build(knee=np.array(knee)))
    assert m["front_knee_angle"] == pytest.approx(knee_angle(syn.HIP, np.array(knee), syn.ANKLE_LANDED), abs=1.0)


def test_known_values():
    m, ph = run(syn.build())
    assert m["head_vertical_movement"] == pytest.approx(0.10, abs=0.01)
    assert m["head_over_front_knee"] == pytest.approx((520 - 600) / syn.TORSO, abs=0.02)
    assert m["front_elbow_height"] == pytest.approx(0.25, abs=0.01)
    assert m["stride_length"] == pytest.approx(0.80, abs=0.03)
    assert m["finish_balance"] == pytest.approx(0.0, abs=0.01)
    assert 26 <= ph.events["contact"] <= 31
    assert 18 <= ph.events["backlift_top"] <= 22
    assert ph.stride_found


def test_mirrored_clip_gives_same_metrics():
    a, _ = run(syn.build())
    b, _ = run(syn.build(mirror=True))
    for k in a:
        assert b[k] == pytest.approx(a[k], abs=1e-6)


def test_missing_landmarks_give_none():
    raw = syn.build()
    raw[:, 25, 3] = 0.1          # front knee never visible
    m, _ = run(raw)
    assert m["front_knee_angle"] is None and m["head_over_front_knee"] is None


def test_short_gaps_are_filled_long_gaps_are_not():
    raw = syn.build()
    raw[20:23, 0, 3] = 0.1       # 3-frame nose gap: filled (limit 0.2 s = 6 frames)
    pose = syn.pose_from(raw)
    assert pose.valid[20:23, 0].all() and pose.filled[20:23, 0].all()
    raw = syn.build()
    raw[20:30, 0, 3] = 0.1       # 10-frame gap: left missing
    pose = syn.pose_from(raw)
    assert not pose.valid[20:30, 0].any()
