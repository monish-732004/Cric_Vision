"""Sequence padding, truncation, sliding windows, and phase alignment."""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class SequenceProcessor:
    """Prepares variable-length feature sequences for ML model input."""

    def pad_or_truncate(
        self,
        feature_matrix: np.ndarray,
        target_length: int = 300,
        padding_value: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (padded_matrix, valid_mask) both of length target_length.

        valid_mask[i] = True if frame i contains real data (not padding).
        """
        N, D = feature_matrix.shape
        if N >= target_length:
            out  = feature_matrix[:target_length]
            mask = np.ones(target_length, dtype=bool)
        else:
            pad  = np.full((target_length - N, D), padding_value, dtype=feature_matrix.dtype)
            out  = np.vstack([feature_matrix, pad])
            mask = np.array([True] * N + [False] * (target_length - N))
        return out, mask

    def sliding_window(
        self,
        feature_matrix: np.ndarray,
        window_size: int = 60,
        stride: int = 10,
    ) -> List[np.ndarray]:
        """Extract overlapping windows of shape (window_size, num_features)."""
        N = feature_matrix.shape[0]
        windows: list[np.ndarray] = []
        start = 0
        while start + window_size <= N:
            windows.append(feature_matrix[start: start + window_size])
            start += stride
        if not windows:
            # Sequence shorter than window — pad the single window
            pad_len = window_size - N
            padded  = np.vstack([
                feature_matrix,
                np.zeros((pad_len, feature_matrix.shape[1]), dtype=feature_matrix.dtype),
            ])
            windows.append(padded)
        return windows

    def align_to_phase(
        self,
        feature_matrix: np.ndarray,
        phase_boundaries: dict,
        per_phase_length: int = 75,
    ) -> np.ndarray:
        """Resample each phase to per_phase_length frames; concatenate.

        phase_boundaries: {"Setup": (0, 60), "Backlift": (60, 130), ...}
        Returns shape (len(phases) * per_phase_length, num_features).
        """
        from scipy.interpolate import interp1d  # type: ignore

        segments: list[np.ndarray] = []
        for phase_name, (start, end) in sorted(phase_boundaries.items(), key=lambda x: x[1][0]):
            seg = feature_matrix[start:end]
            if len(seg) < 2:
                seg = np.tile(feature_matrix[start:start+1], (2, 1)) if start < len(feature_matrix) else np.zeros((2, feature_matrix.shape[1]))
            old_xs  = np.linspace(0, 1, len(seg))
            new_xs  = np.linspace(0, 1, per_phase_length)
            resampled = np.zeros((per_phase_length, feature_matrix.shape[1]))
            for feat_idx in range(feature_matrix.shape[1]):
                f = interp1d(old_xs, seg[:, feat_idx], kind="linear", fill_value="extrapolate")
                resampled[:, feat_idx] = f(new_xs)
            segments.append(resampled)

        if not segments:
            return self.pad_or_truncate(feature_matrix, per_phase_length * 4)[0]

        return np.vstack(segments)
