"""Video augmentation utilities using Albumentations."""
from __future__ import annotations

import logging
import random
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Left-handed batter shot remapping after horizontal flip
_FLIP_LABEL_MAP: dict[str, str] = {
    "cover_drive": "straight_drive",
    "straight_drive": "cover_drive",
    "late_cut": "square_cut",
    "square_cut": "late_cut",
    "flick": "hook",
    "hook": "flick",
    "lofted": "lofted",
    "pull": "pull",
    "defensive": "defensive",
    "sweep": "sweep",
}

SHOT_CLASS_LIST = [
    "cover_drive", "defensive", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight_drive", "sweep",
]


def _build_flip_idx_map() -> dict[int, int]:
    out = {}
    for i, shot in enumerate(SHOT_CLASS_LIST):
        mapped = _FLIP_LABEL_MAP.get(shot, shot)
        j = SHOT_CLASS_LIST.index(mapped) if mapped in SHOT_CLASS_LIST else i
        out[i] = j
    return out


FLIP_IDX_MAP = _build_flip_idx_map()


class VideoAugmentor:
    """Augments a sequence of frames for training.

    Uses Albumentations pixel-level augmentations applied consistently
    across all frames in a clip, plus temporal jitter.
    """

    def __init__(self, p_flip: float = 0.5, p_color: float = 0.5) -> None:
        self.p_flip = p_flip
        self.p_color = p_color
        self._transform = None
        self._try_init()

    def _try_init(self) -> None:
        try:
            import albumentations as A  # type: ignore

            self._transform = A.Compose(
                [
                    A.RandomBrightnessContrast(p=0.5),
                    A.GaussNoise(p=0.3),
                    A.RandomCropFromBorders(crop_left=0.05, crop_right=0.05, crop_top=0.05, crop_bottom=0.05, p=0.4),
                ],
                additional_targets={f"image{i}": "image" for i in range(1, 50)},
            )
            logger.info("Albumentations augmentation pipeline ready.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Albumentations unavailable (%s) — identity augmentor.", exc)

    def augment_clip(
        self,
        frames: list[np.ndarray],
        label_idx: int,
        task: str = "shot",
    ) -> tuple[list[np.ndarray], int]:
        """Apply augmentation to a list of HWC uint8 frames.

        Args:
            frames: List of (H, W, 3) uint8 arrays.
            label_idx: Integer class label.
            task: 'shot' or 'delivery'.

        Returns:
            (augmented_frames, possibly_remapped_label_idx)
        """
        frames = list(frames)

        # Temporal jitter: randomly drop up to 20% of frames and re-sample
        if random.random() < 0.3 and len(frames) > 5:
            n_drop = max(1, int(len(frames) * 0.2))
            drop_idx = set(random.sample(range(len(frames)), n_drop))
            frames = [f for i, f in enumerate(frames) if i not in drop_idx]

        # Horizontal flip with label remapping
        if random.random() < self.p_flip:
            frames = [np.fliplr(f).copy() for f in frames]
            if task == "shot":
                label_idx = FLIP_IDX_MAP.get(label_idx, label_idx)

        # Pixel-level augmentation (same transform parameters for all frames)
        if self._transform is not None and random.random() < self.p_color:
            primary = frames[0]
            extra = {f"image{i}": frames[i] for i in range(1, len(frames))}
            result = self._transform(image=primary, **extra)
            frames = [result["image"]] + [result[f"image{i}"] for i in range(1, len(frames))]

        return frames, label_idx

    @staticmethod
    def random_crop_resize(
        frames: list[np.ndarray],
        target_size: tuple[int, int] = (224, 224),
        crop_scale: float = 0.85,
    ) -> list[np.ndarray]:
        """Crop a random sub-region and resize back to *target_size*."""
        import cv2

        if not frames:
            return frames
        h, w = frames[0].shape[:2]
        ch, cw = int(h * crop_scale), int(w * crop_scale)
        y0 = random.randint(0, h - ch)
        x0 = random.randint(0, w - cw)
        out = []
        for f in frames:
            cropped = f[y0: y0 + ch, x0: x0 + cw]
            resized = cv2.resize(cropped, target_size)
            out.append(resized)
        return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    aug = VideoAugmentor()
    dummy_frames = [np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8) for _ in range(30)]
    augmented, new_label = aug.augment_clip(dummy_frames, label_idx=0, task="shot")
    print(f"Augmented {len(augmented)} frames; new label: {new_label}")
    print("Flip map:", FLIP_IDX_MAP)
