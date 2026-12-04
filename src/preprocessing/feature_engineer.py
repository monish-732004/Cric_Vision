"""Cricket-specific biomechanical feature engineering from pose landmarks."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Computes joint angles, derivatives, segment vectors, CoM, and symmetry scores."""

    JOINT_ANGLES: dict[str, tuple[str, str, str]] = {
        "right_elbow_angle": ("right_shoulder", "right_elbow",    "right_wrist"),
        "left_elbow_angle":  ("left_shoulder",  "left_elbow",     "left_wrist"),
        "right_knee_angle":  ("right_hip",      "right_knee",     "right_ankle"),
        "left_knee_angle":   ("left_hip",       "left_knee",      "left_ankle"),
        "right_hip_angle":   ("right_shoulder", "right_hip",      "right_knee"),
        "left_hip_angle":    ("left_shoulder",  "left_hip",       "left_knee"),
        "shoulder_angle":    ("left_shoulder",  "right_shoulder", "right_elbow"),
        "trunk_lean_angle":  ("left_shoulder",  "left_hip",       "left_knee"),
    }

    LANDMARK_INDICES: dict[str, int] = {
        "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
        "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
        "left_hip": 23, "right_hip": 24, "left_knee": 25, "right_knee": 26,
        "left_ankle": 27, "right_ankle": 28,
    }

    # Body segment vectors: (proximal, distal) landmark names
    SEGMENTS = {
        "upper_arm_right": ("right_shoulder", "right_elbow"),
        "forearm_right":   ("right_elbow",    "right_wrist"),
        "upper_arm_left":  ("left_shoulder",  "left_elbow"),
        "forearm_left":    ("left_elbow",     "left_wrist"),
        "thigh_right":     ("right_hip",      "right_knee"),
        "shin_right":      ("right_knee",     "right_ankle"),
        "thigh_left":      ("left_hip",       "left_knee"),
        "shin_left":       ("left_knee",      "left_ankle"),
    }

    def compute_all_features(self, landmarks: np.ndarray) -> dict:
        """Compute all biomechanical features.

        Args:
            landmarks: shape (N, 33, 3) normalized landmarks

        Returns dict with joint_angles, angular_velocity, angular_accel,
                segment_vectors, com_trajectory, symmetry_scores,
                feature_matrix, feature_names.
        """
        N = landmarks.shape[0]

        # ── Joint angles ─────────────────────────────────────────────────────
        joint_angles: dict[str, np.ndarray] = {}
        for name, (a_name, b_name, c_name) in self.JOINT_ANGLES.items():
            a_idx = self.LANDMARK_INDICES[a_name]
            b_idx = self.LANDMARK_INDICES[b_name]
            c_idx = self.LANDMARK_INDICES[c_name]
            angles = np.array([
                self.compute_angle(
                    landmarks[t, a_idx],
                    landmarks[t, b_idx],
                    landmarks[t, c_idx],
                )
                for t in range(N)
            ])
            joint_angles[name] = angles

        # ── Derivatives ──────────────────────────────────────────────────────
        angular_velocity: dict[str, np.ndarray] = {}
        angular_accel:    dict[str, np.ndarray] = {}
        for name, angles in joint_angles.items():
            vel, acc = self.compute_angular_derivatives(angles)
            angular_velocity[name] = vel
            angular_accel[name]    = acc

        # ── Segment unit vectors ──────────────────────────────────────────────
        segment_vectors: dict[str, np.ndarray] = {}
        for seg_name, (prox, dist) in self.SEGMENTS.items():
            pi = self.LANDMARK_INDICES.get(prox)
            di = self.LANDMARK_INDICES.get(dist)
            if pi is None or di is None:
                continue
            vecs = landmarks[:, di, :] - landmarks[:, pi, :]
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            segment_vectors[seg_name] = vecs / norms

        # ── Center-of-mass proxy ─────────────────────────────────────────────
        com_trajectory = landmarks.mean(axis=1)  # (N, 3)

        # ── Symmetry scores ───────────────────────────────────────────────────
        symmetry_pairs = [
            ("right_elbow_angle", "left_elbow_angle"),
            ("right_knee_angle",  "left_knee_angle"),
            ("right_hip_angle",   "left_hip_angle"),
        ]
        symmetry_scores: dict[str, float] = {}
        for r_name, l_name in symmetry_pairs:
            if r_name in joint_angles and l_name in joint_angles:
                diff = np.abs(joint_angles[r_name] - joint_angles[l_name])
                symmetry_scores[r_name.replace("right_", "")] = float(1.0 - diff.mean() / 180.0)

        # ── Feature matrix ────────────────────────────────────────────────────
        cols: list[np.ndarray] = []
        names: list[str] = []
        for k, v in joint_angles.items():
            cols.append(v); names.append(k)
        for k, v in angular_velocity.items():
            cols.append(v); names.append(f"vel_{k}")
        for k, v in angular_accel.items():
            cols.append(v); names.append(f"acc_{k}")
        cols.append(com_trajectory[:, 0]); names.append("com_x")
        cols.append(com_trajectory[:, 1]); names.append("com_y")
        cols.append(com_trajectory[:, 2]); names.append("com_z")

        feature_matrix = np.column_stack(cols)  # (N, num_features)

        return {
            "joint_angles":     joint_angles,
            "angular_velocity": angular_velocity,
            "angular_accel":    angular_accel,
            "segment_vectors":  segment_vectors,
            "com_trajectory":   com_trajectory,
            "symmetry_scores":  symmetry_scores,
            "feature_matrix":   feature_matrix,
            "feature_names":    names,
        }

    @staticmethod
    def compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        """Interior angle at vertex b (degrees, 0–180)."""
        ba = a - b
        bc = c - b
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        if norm_ba < 1e-8 or norm_bc < 1e-8:
            return 0.0
        cos_val = np.dot(ba, bc) / (norm_ba * norm_bc)
        cos_val = float(np.clip(cos_val, -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_val)))

    def compute_angular_derivatives(
        self,
        angles: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """First and second derivatives of an angle sequence."""
        try:
            from scipy.signal import savgol_filter  # type: ignore
            smoothed = savgol_filter(angles, window_length=min(5, len(angles)), polyorder=min(1, len(angles) - 1))
        except Exception:
            smoothed = angles.copy()
        velocity     = np.gradient(smoothed)
        acceleration = np.gradient(velocity)
        return velocity, acceleration

    def scale_features(
        self,
        feature_matrix: np.ndarray,
        scaler_path: Optional[str] = None,
    ) -> np.ndarray:
        """StandardScaler normalization. Load from path if provided, else fit new."""
        from sklearn.preprocessing import StandardScaler
        import joblib

        if scaler_path:
            try:
                scaler = joblib.load(scaler_path)
                return scaler.transform(feature_matrix)
            except Exception:
                pass

        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_matrix)

        if scaler_path:
            try:
                import pathlib
                pathlib.Path(scaler_path).parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(scaler, scaler_path)
            except Exception as exc:
                logger.warning("Could not save scaler: %s", exc)

        return scaled
