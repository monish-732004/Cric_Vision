"""One test per "can't analyse" trigger, plus a clean clip that must pass."""
import numpy as np

from coaching import guard, phases
from tests.coaching import synthetic as syn


def codes(raw, motion=None):
    pose = syn.pose_from(raw, motion)
    return {p["code"] for p in guard.check(pose, phases.detect(pose, "right"))}


def test_clean_clip_passes():
    assert codes(syn.build()) == set()


def test_early_contact():
    # The clip starts mid-shot: drop the stance and backlift, so contact lands in the first 15 %.
    assert "early_contact" in codes(syn.build()[25:])


def test_no_stride():
    assert "no_stride" in codes(syn.build(stride=False))


def test_camera_moved():
    motion = [None] + [{"zoom": 1.01, "dx": 0.0, "dy": 0.0} for _ in range(syn.N - 1)]   # ~1.8x zoom
    assert "camera_moved" in codes(syn.build(), motion)


def test_camera_panned():
    motion = [None] + [{"zoom": 1.0, "dx": 3.0, "dy": 0.0} for _ in range(syn.N - 1)]    # 177 px pan
    assert "camera_moved" in codes(syn.build(), motion)


def test_person_switch():
    raw = syn.build()
    raw[45:, :, 0] += 0.4        # a different person 2 torso lengths away takes over the track
    assert "person_switch" in codes(raw)


def test_low_visibility():
    raw = syn.build()
    raw[::4, :, 3] = 0.2         # 25 % of frames low-visibility (limit 20 %)
    assert "low_visibility" in codes(raw)


def test_low_visibility_below_limit_passes():
    raw = syn.build()
    raw[::8, :, 3] = 0.2         # 12.5 % of frames, under the limit
    assert "low_visibility" not in codes(raw)


def test_every_reason_has_a_tip():
    raw = syn.build(stride=False)[25:]
    pose = syn.pose_from(raw)
    for p in guard.check(pose, phases.detect(pose, "right")):
        assert p["tip"] and p["reason"]
