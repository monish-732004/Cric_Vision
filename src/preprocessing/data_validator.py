"""Schema validation and outlier detection for preprocessing outputs."""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_EXPECTED_ANGLES = {
    "right_elbow_angle", "left_elbow_angle", "right_knee_angle",
    "left_knee_angle", "right_hip_angle", "left_hip_angle",
    "shoulder_angle", "trunk_lean_angle",
}


class DataValidator:
    """Validates data at each preprocessing stage. Raises ValueError on hard failures."""

    def validate_video_meta(self, meta: dict) -> bool:
        frames = meta.get("frames", [])
        if len(frames) < 30:
            raise ValueError(f"Too few frames: {len(frames)} (need ≥ 30)")
        fps = meta.get("source_fps", 0)
        if fps < 5:
            raise ValueError(f"Implausible FPS: {fps}")
        if not frames:
            raise ValueError("Empty frames list")
        shape0 = frames[0].shape
        for i, f in enumerate(frames):
            if f.shape != shape0:
                raise ValueError(f"Frame {i} shape {f.shape} differs from first {shape0}")
            if f.dtype != np.float32:
                raise ValueError(f"Frame {i} dtype {f.dtype} — expected float32")
        return True

    def validate_pose_output(self, pose: dict) -> bool:
        lm = pose.get("landmarks")
        if lm is None:
            raise ValueError("'landmarks' key missing from pose output")
        if lm.ndim != 3 or lm.shape[1] != 33:
            raise ValueError(f"landmarks shape {lm.shape} — expected (N, 33, 4)")
        if lm.shape[0] < 10:
            raise ValueError(f"Too few pose frames: {lm.shape[0]} (need ≥ 10)")

        angles = pose.get("joint_angles", {})
        missing = _EXPECTED_ANGLES - set(angles.keys())
        if missing:
            raise ValueError(f"Missing joint angles: {missing}")
        for k, arr in angles.items():
            if np.isnan(arr).any():
                raise ValueError(f"NaN in joint angle '{k}'")
        return True

    def validate_feature_matrix(self, features: np.ndarray) -> bool:
        """Log warnings; never raise."""
        if np.isnan(features).any():
            n = int(np.isnan(features).sum())
            logger.warning("Feature matrix contains %d NaN values", n)
            return False
        if np.isinf(features).any():
            n = int(np.isinf(features).sum())
            logger.warning("Feature matrix contains %d Inf values", n)
            return False
        # Plausibility: joint angles in first 8 columns should be 0–180
        angle_cols = features[:, :8]
        if (angle_cols < 0).any() or (angle_cols > 180).any():
            logger.warning("Some joint angles outside [0, 180]°")
        # Velocities (cols 8–16) should be < 500 deg/frame
        if features.shape[1] > 16:
            vel_cols = features[:, 8:16]
            if (np.abs(vel_cols) > 500).any():
                logger.warning("Angular velocities exceed 500°/frame — possible tracking error")
        return True

    def detect_duplicate_sequences(
        self,
        seq_a: np.ndarray,
        seq_b: np.ndarray,
        threshold: float = 0.98,
    ) -> bool:
        """Return True if sequences are near-identical (data-leak risk).

        Uses mean absolute difference normalized by range as a fast proxy for DTW.
        """
        n = min(len(seq_a), len(seq_b))
        a = seq_a[:n]
        b = seq_b[:n]
        rng = float(np.abs(a).max() + 1e-8)
        mad = float(np.mean(np.abs(a - b)))
        similarity = 1.0 - mad / rng
        return similarity > threshold
