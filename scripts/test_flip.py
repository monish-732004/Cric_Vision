"""Unit checks for flip_features() — the horizontal-mirror augmentation.

Run:  py -3 scripts/test_flip.py
Exits non-zero if any check fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import flip_features  # noqa: E402


def _rand(T: int, F: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, F)).astype(np.float32)


def check_involution(F: int) -> None:
    """flip(flip(x)) must equal x exactly."""
    x = _rand(90, F)
    back = flip_features(flip_features(x))
    assert np.array_equal(back, x), f"involution failed for F={F}"
    # flipping once must actually change something (not a no-op)
    assert not np.array_equal(flip_features(x), x), f"flip was a no-op for F={F}"
    print(f"  ✓ involution + non-trivial    (F={F})")


def check_angle_pairs() -> None:
    """Valid L/R pairs (0,1),(2,3),(4,5) swap; 6,7 stay put; in all 3 blocks."""
    x = _rand(5, 111)
    y = flip_features(x)
    for lo in (0, 8, 16):
        for a, b in [(lo, lo + 1), (lo + 2, lo + 3), (lo + 4, lo + 5)]:
            assert np.array_equal(y[:, a], x[:, b]), f"pair ({a},{b}) not swapped"
            assert np.array_equal(y[:, b], x[:, a]), f"pair ({a},{b}) not swapped"
        # indices 6 and 7 have no mirror partner — must be unchanged
        assert np.array_equal(y[:, lo + 6], x[:, lo + 6]), f"idx {lo+6} changed"
        assert np.array_equal(y[:, lo + 7], x[:, lo + 7]), f"idx {lo+7} changed"
    print("  ✓ angle/vel/accel L-R pairs swapped, 6/7 untouched")


def check_com() -> None:
    """CoM x (col 24) negated; y,z (25,26) unchanged."""
    x = _rand(5, 111)
    y = flip_features(x)
    assert np.allclose(y[:, 24], -x[:, 24]), "CoM x not negated"
    assert np.array_equal(y[:, 25], x[:, 25]), "CoM y changed"
    assert np.array_equal(y[:, 26], x[:, 26]), "CoM z changed"
    print("  ✓ CoM x negated, y/z unchanged")


def check_hands() -> None:
    """R/L hand blocks swapped AND every landmark x negated (both hands)."""
    x = _rand(5, 111)
    y = flip_features(x)
    # Expected: new right block = old left block with x negated, and vice versa.
    exp_r = x[:, 69:111].copy(); exp_r[:, 0::3] *= -1
    exp_l = x[:, 27:69].copy();  exp_l[:, 0::3] *= -1
    assert np.allclose(y[:, 27:69],  exp_r), "right-hand block wrong after flip"
    assert np.allclose(y[:, 69:111], exp_l), "left-hand block wrong after flip"
    # Explicit x-negation spot check across both blocks
    x_cols = list(range(27, 111, 3))
    assert len(x_cols) == 28, f"expected 28 hand-x columns, got {len(x_cols)}"
    print("  ✓ hand blocks swapped + all 28 landmark x-coords negated")


def check_v1_safe() -> None:
    """v1 (F=27) has no hand block; flip must not touch cols >= 27."""
    x = _rand(5, 27)
    y = flip_features(x)
    assert y.shape == x.shape
    # CoM still negated for v1 too
    assert np.allclose(y[:, 24], -x[:, 24]), "v1 CoM x not negated"
    print("  ✓ v1 (27-dim) handled without hand block")


# ── True-mirror correctness ──────────────────────────────────────────────────
# The involution checks above only prove flip undoes itself — the old buggy 6<->7
# swap would have passed them too. This check proves flip_features is an actual
# geometric mirror: mirror the raw landmarks, re-extract features with the SAME
# helpers the preprocessing script uses, and compare to flip_features().

# MediaPipe-pose left/right landmark index pairs (33-landmark model); 0 = nose (central).
MP_LR_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]
# Dead KI-1 columns only: index 7 duplicates L-hip, plus its velocity and accel.
DEAD_KI1 = {7, 15, 23}


def _extract_111(pose, rhand, lhand, _a, _hv, JA, LI):
    """Replicate preprocess_cricshot10k_v2.process_clip's feature math (T,111)."""
    from scipy.signal import savgol_filter
    T = len(pose)
    ang = np.array([[_a(pose[t, LI[a]], pose[t, LI[b]], pose[t, LI[c]])
                     for a, b, c in JA] for t in range(T)], dtype=np.float32)
    com = pose.mean(axis=1).astype(np.float32)                       # (T,3)
    hands = np.array([np.concatenate([_hv(rhand[t]), _hv(lhand[t])])
                      for t in range(T)], dtype=np.float32)          # (T,84)
    smooth = savgol_filter(ang, window_length=min(5, T), polyorder=min(1, T - 1), axis=0)
    vel = np.gradient(smooth, axis=0).astype(np.float32)
    acc = np.gradient(vel, axis=0).astype(np.float32)
    return np.concatenate([ang, vel, acc, com, hands], axis=1).astype(np.float32)


def check_true_mirror() -> None:
    try:
        from preprocess_cricshot10k_v2 import (
            _angle as _a, _hand_vec as _hv, JOINT_ANGLES as JA, LANDMARK_IDX as LI,
        )
    except Exception as e:                      # cv2/mediapipe import side effects
        print(f"  ~ true-mirror check SKIPPED (cannot import preprocessing: {e})")
        return

    rng = np.random.default_rng(7)
    T = 12
    pose  = rng.standard_normal((T, 33, 3)).astype(np.float32)
    rhand = rng.standard_normal((T, 21, 3)).astype(np.float32)
    lhand = rng.standard_normal((T, 21, 3)).astype(np.float32)

    feat = _extract_111(pose, rhand, lhand, _a, _hv, JA, LI)

    # Image-space mirror: x -> 1-x, swap L/R pose indices, swap the two hands.
    pose_m = pose.copy(); pose_m[:, :, 0] = 1 - pose_m[:, :, 0]
    for a, b in MP_LR_PAIRS:
        pose_m[:, [a, b], :] = pose_m[:, [b, a], :]
    rhand_m = lhand.copy(); rhand_m[:, :, 0] = 1 - rhand_m[:, :, 0]
    lhand_m = rhand.copy(); lhand_m[:, :, 0] = 1 - lhand_m[:, :, 0]

    mirrored = _extract_111(pose_m, rhand_m, lhand_m, _a, _hv, JA, LI)

    # flip_features negates com_x, which only mirrors about the frame centre (0.5).
    centred = feat.copy()
    centred[:, 24] -= 0.5
    flipped = flip_features(centred)
    flipped[:, 24] += 0.5

    failures = {}
    for c in range(111):
        if c in DEAD_KI1:
            continue
        tol = 1e-2 if c < 24 else 1e-3           # angle blocks are in degrees
        diff = float(np.abs(mirrored[:, c] - flipped[:, c]).max())
        if diff >= tol:
            failures[c] = round(diff, 3)
    assert not failures, f"flip_features is not a true mirror on columns {failures}"
    print("  ✓ true mirror matches every column except dead KI-1 (7/15/23)")


def main() -> None:
    print("flip_features unit checks:")
    check_involution(111)
    check_involution(27)
    check_angle_pairs()
    check_com()
    check_hands()
    check_v1_safe()
    check_true_mirror()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
