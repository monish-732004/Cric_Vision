"""Video preprocessing — frame extraction, quality filtering, augmentation."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """Frame-level video preprocessing with quality checks and augmentation.

    Args:
        target_fps: Downsample to this FPS.
        max_frames: Hard cap on returned frames.
        output_size: (W, H) resize target.
        quality_threshold: Minimum Laplacian variance for sharpness.
        motion_threshold: Minimum mean optical-flow magnitude to detect action.
    """

    def __init__(
        self,
        target_fps: int = 30,
        max_frames: int = 300,
        output_size: Tuple[int, int] = (256, 256),
        quality_threshold: float = 100.0,
        motion_threshold: float = 0.5,
    ) -> None:
        self.target_fps        = target_fps
        self.max_frames        = max_frames
        self.output_size       = output_size
        self.quality_threshold = quality_threshold
        self.motion_threshold  = motion_threshold

    # ── Public API ────────────────────────────────────────────────────────────

    def preprocess(self, video_path: str) -> dict:
        """Extract, quality-filter, and normalize frames from a video file.

        Returns:
            {frames, source_fps, target_fps, total_frames_sampled, quality_report}
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        source_fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_src    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_step   = max(1, int(source_fps / self.target_fps))

        frames_read = frames_kept = frames_rejected = 0
        frames: list[np.ndarray] = []

        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_step == 0:
                frames_read += 1
                lap_var = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                if lap_var >= self.quality_threshold:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    inter = cv2.INTER_AREA if frame.shape[1] > self.output_size[0] else cv2.INTER_CUBIC
                    frame = cv2.resize(frame, self.output_size, interpolation=inter)
                    frames.append(frame.astype(np.float32) / 255.0)
                    frames_kept += 1
                else:
                    frames_rejected += 1
                if frames_kept >= self.max_frames:
                    break
            idx += 1
        cap.release()

        blur_ratio = frames_rejected / max(frames_read, 1)
        logger.info(
            "Preprocessed %s: kept %d/%d frames (blur_ratio=%.2f)",
            Path(video_path).name, frames_kept, frames_read, blur_ratio,
        )

        return {
            "frames":               frames,
            "source_fps":           source_fps,
            "target_fps":           self.target_fps,
            "total_frames_sampled": frames_kept,
            "quality_report": {
                "frames_read":          frames_read,
                "frames_kept":          frames_kept,
                "frames_rejected_blur": frames_rejected,
                "blur_ratio":           blur_ratio,
            },
        }

    def detect_action_region(self, frames: List[np.ndarray]) -> Tuple[int, int]:
        """Return (start_idx, end_idx) trimmed to actual action region using optical flow."""
        if len(frames) < 2:
            return (0, len(frames) - 1)

        magnitudes: list[float] = []
        prev_gray = cv2.cvtColor((frames[0] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        for f in frames[1:]:
            gray = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            magnitudes.append(float(np.mean(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2))))
            prev_gray = gray

        start = next((i for i, m in enumerate(magnitudes) if m > self.motion_threshold), 0)
        end   = max((i for i, m in enumerate(magnitudes) if m > self.motion_threshold), default=len(frames) - 2)

        start = max(0, start - 10)
        end   = min(len(frames) - 1, end + 11)
        return (start, end)

    def augment(
        self,
        frames: List[np.ndarray],
        augment_config: Optional[dict] = None,
    ) -> List[List[np.ndarray]]:
        """Return [original] + augmented frame sequences for training."""
        cfg = augment_config or {}
        results: list[list[np.ndarray]] = [frames]

        rng = np.random.default_rng()

        # Horizontal flip (batting only — set do_flip=True in config for batting)
        if cfg.get("horizontal_flip", True):
            results.append([np.fliplr(f).copy() for f in frames])

        # Brightness jitter ±15%
        factor = 1.0 + rng.uniform(-0.15, 0.15)
        results.append([np.clip(f * factor, 0, 1).astype(np.float32) for f in frames])

        # Contrast jitter ±10%
        contrast = 1.0 + rng.uniform(-0.10, 0.10)
        results.append([np.clip(0.5 + (f - 0.5) * contrast, 0, 1).astype(np.float32) for f in frames])

        # Temporal jitter — randomly drop up to 3 frames
        if len(frames) > 4:
            drop = sorted(random.sample(range(len(frames)), min(3, len(frames) - 1)))
            kept = [f for i, f in enumerate(frames) if i not in drop]
            results.append(kept)

        # Gaussian noise sigma=0.02
        noise = (rng.standard_normal((len(frames), *frames[0].shape)) * 0.02).astype(np.float32)
        results.append([np.clip(f + n, 0, 1) for f, n in zip(frames, noise)])

        return results
