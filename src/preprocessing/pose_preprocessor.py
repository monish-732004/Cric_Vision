"""Pose landmark cleaning, smoothing, and body-relative normalization."""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


class PosePreprocessor:
    """Cleans and normalizes raw MediaPipe landmark sequences.

    Solves:
    - Flickering landmarks
    - Missing/low-visibility landmarks (linear interpolation)
    - Scale variance between players (body-relative normalization)
    """

    VISIBILITY_THRESHOLD = 0.5

    # MediaPipe landmark indices used for body normalization
    L_HIP, R_HIP       = 23, 24
    L_SHOULDER, R_SHOULDER = 11, 12
    L_WRIST, R_WRIST    = 15, 16

    def clean(
        self,
        landmarks: np.ndarray,
        visibility_mask: np.ndarray,
    ) -> np.ndarray:
        """Interpolate missing landmarks and apply Savitzky-Golay smoothing.

        Args:
            landmarks:       shape (N, 33, 4) — (x, y, z, visibility)
            visibility_mask: shape (N,)       — True if pose detected this frame

        Returns: cleaned landmarks shape (N, 33, 4)
        """
        try:
            from scipy.signal import savgol_filter  # type: ignore
            _has_scipy = True
        except ImportError:
            _has_scipy = False

        out = landmarks.copy()
        N   = out.shape[0]
        xs  = np.arange(N, dtype=float)

        for j in range(33):
            vis = out[:, j, 3]
            missing = (vis < self.VISIBILITY_THRESHOLD) | (~visibility_mask)

            for coord in range(3):
                signal = out[:, j, coord].copy()
                if missing.any() and not missing.all():
                    valid_xs = xs[~missing]
                    valid_ys = signal[~missing]
                    signal   = np.interp(xs, valid_xs, valid_ys)
                elif missing.all():
                    # Nothing to interpolate — leave as is
                    pass

                if _has_scipy and len(signal) >= 5:
                    signal = savgol_filter(signal, window_length=5, polyorder=2)

                out[:, j, coord] = np.clip(signal, 0.0, 1.0)

        return out

    def normalize_to_body(self, landmarks: np.ndarray) -> np.ndarray:
        """Body-relative normalization: mid-hip = origin, torso = 1.0 unit.

        Args:
            landmarks: shape (N, 33, 4) — cleaned landmarks with visibility

        Returns: shape (N, 33, 3) — x, y, z only (visibility dropped)
        """
        out = landmarks[:, :, :3].copy()  # drop visibility

        mid_hip      = (out[:, self.L_HIP, :]      + out[:, self.R_HIP,      :]) / 2  # (N, 3)
        mid_shoulder = (out[:, self.L_SHOULDER, :] + out[:, self.R_SHOULDER, :]) / 2  # (N, 3)

        torso_vec    = mid_shoulder - mid_hip
        torso_length = np.linalg.norm(torso_vec, axis=1, keepdims=True)  # (N, 1)
        torso_length = np.maximum(torso_length, 1e-6)  # avoid div-by-zero

        # Translate (vectorized across all 33 joints)
        out -= mid_hip[:, np.newaxis, :]     # (N, 33, 3)
        out /= torso_length[:, np.newaxis, :]

        # Handedness normalization: flip x if player is left-handed
        mean_lw_x = float(out[:, self.L_WRIST, 0].mean())
        mean_rw_x = float(out[:, self.R_WRIST, 0].mean())
        if mean_lw_x > mean_rw_x:
            out[:, :, 0] *= -1

        return out

    def detect_outlier_frames(self, landmarks: np.ndarray) -> np.ndarray:
        """Return bool mask (N,) — True for frames with implausible landmark jumps."""
        if landmarks.shape[0] < 2:
            return np.zeros(landmarks.shape[0], dtype=bool)

        coords = landmarks[:, :, :3]  # (N, 33, 3)
        diff   = np.linalg.norm(coords[1:] - coords[:-1], axis=(1, 2))  # (N-1,)

        mean_d = diff.mean()
        std_d  = diff.std()
        threshold = mean_d + 3 * std_d

        outlier = np.concatenate([[False], diff > threshold])

        # Replace outlier frames via linear interpolation
        if outlier.any():
            xs = np.arange(len(landmarks), dtype=float)
            for j in range(33):
                for c in range(3):
                    signal   = landmarks[:, j, c].copy()
                    valid    = ~outlier
                    signal   = np.interp(xs, xs[valid], signal[valid])
                    landmarks[:, j, c] = signal

        return outlier
