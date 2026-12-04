"""PyTorch Dataset classes for cricket clip classification."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data_utils.augmentation import VideoAugmentor
from src.pipeline.video_preprocessor import VideoPreprocessor, _IMAGENET_MEAN, _IMAGENET_STD

logger = logging.getLogger(__name__)


class CricketClipDataset(Dataset):
    """Dataset for clip-level cricket action classification.

    Args:
        annotations_csv: Path to CSV with columns
            [clip_id, label_idx, label_name, split].
        frames_root: Root directory containing per-clip frame sub-directories.
        sequence_length: Number of frames per clip tensor.
        resize: (H, W) for each frame.
        split: 'train', 'val', or 'test'.
        task: 'shot' or 'delivery' (for augmentation label remapping).
    """

    def __init__(
        self,
        annotations_csv: Path,
        frames_root: Path,
        sequence_length: int = 30,
        resize: tuple[int, int] = (224, 224),
        split: str = "train",
        task: str = "shot",
    ) -> None:
        self.frames_root = Path(frames_root)
        self.sequence_length = sequence_length
        self.resize = resize
        self.split = split
        self.task = task

        df = pd.read_csv(annotations_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.preprocessor = VideoPreprocessor(resize=resize)
        self.augmentor = VideoAugmentor() if split == "train" else None

        logger.info(
            "CricketClipDataset[%s] — %d clips, task=%s", split, len(self.df), task
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.df.iloc[idx]
        clip_id: str = str(row["clip_id"])
        label_idx: int = int(row["label_idx"])

        clip_dir = self.frames_root / clip_id
        tensor = self.preprocessor.build_clip_tensor(
            clip_dir, clip_id, self.sequence_length, self.resize
        )

        if self.augmentor is not None:
            # Convert tensor back to numpy for augmentation, then re-normalise
            frames_np = self._tensor_to_frames(tensor)
            frames_np, label_idx = self.augmentor.augment_clip(
                frames_np, label_idx, task=self.task
            )
            tensor = self._frames_to_tensor(frames_np)

        return tensor, label_idx, clip_id

    def _tensor_to_frames(self, tensor: torch.Tensor) -> list[np.ndarray]:
        """Convert (T, C, H, W) normalised tensor → list of uint8 HWC arrays."""
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)
        unnorm = tensor.unsqueeze(0) * std + mean  # (1, T, C, H, W)
        unnorm = (unnorm.squeeze(0).permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).astype(np.uint8)
        return [unnorm[i] for i in range(unnorm.shape[0])]

    def _frames_to_tensor(self, frames: list[np.ndarray]) -> torch.Tensor:
        """Convert list of uint8 HWC arrays → normalised (T, C, H, W) tensor."""
        import torchvision.transforms.functional as TF

        tensors = []
        mean, std = _IMAGENET_MEAN, _IMAGENET_STD
        for f in frames:
            t = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            t = TF.normalize(t, mean, std)
            tensors.append(t)
        while len(tensors) < self.sequence_length:
            tensors.append(torch.zeros(3, *self.resize))
        return torch.stack(tensors[: self.sequence_length])

    @classmethod
    def from_cricshot10(
        cls,
        root_dir: Path,
        frames_root: Optional[Path] = None,
        **kwargs,
    ) -> "CricketClipDataset":
        """Build a CricketClipDataset from a CricShot10-structured directory.

        Expected structure:
            root_dir/
                {class_name}/
                    {clip_id}.mp4 (or already-extracted frame folders)

        An annotations CSV is built automatically and saved alongside root_dir.
        """
        root_dir = Path(root_dir)
        if frames_root is None:
            frames_root = root_dir / "frames"

        records = []
        for split in ["train", "val", "test"]:
            split_dir = root_dir / split
            if not split_dir.exists():
                continue
            for label_dir in sorted(split_dir.iterdir()):
                if not label_dir.is_dir():
                    continue
                label_name = label_dir.name
                label_idx = _shot_label_idx(label_name)
                for clip in sorted(label_dir.iterdir()):
                    records.append({
                        "clip_id": clip.stem,
                        "label_idx": label_idx,
                        "label_name": label_name,
                        "split": split,
                    })

        if not records:
            logger.warning("No clips found under %s — using synthetic annotations.", root_dir)
            records = _synthetic_annotations()

        ann_csv = root_dir / "annotations.csv"
        pd.DataFrame(records).to_csv(ann_csv, index=False)
        logger.info("Saved annotations CSV: %s (%d rows)", ann_csv, len(records))

        return cls(ann_csv, frames_root, **kwargs)

    def class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights for cross-entropy loss."""
        counts = self.df["label_idx"].value_counts().sort_index()
        weights = 1.0 / counts.values.astype(float)
        weights /= weights.sum()
        return torch.tensor(weights, dtype=torch.float32)


def _shot_label_idx(name: str) -> int:
    SHOT_CLASSES = [
        "cover_drive", "defensive", "flick", "hook", "late_cut",
        "lofted", "pull", "square_cut", "straight_drive", "sweep",
    ]
    try:
        return SHOT_CLASSES.index(name)
    except ValueError:
        return 0


def _synthetic_annotations() -> list[dict]:
    """Generate plausible synthetic annotations for testing."""
    import random

    rng = random.Random(42)
    SHOT_CLASSES = [
        "cover_drive", "defensive", "flick", "hook", "late_cut",
        "lofted", "pull", "square_cut", "straight_drive", "sweep",
    ]
    records = []
    for split, n in [("train", 100), ("val", 20), ("test", 20)]:
        for i in range(n):
            label_name = rng.choice(SHOT_CLASSES)
            records.append({
                "clip_id": f"synthetic_{split}_{i:04d}",
                "label_idx": SHOT_CLASSES.index(label_name),
                "label_name": label_name,
                "split": split,
            })
    return records


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Build synthetic dataset
        records = _synthetic_annotations()
        ann_csv = tmp / "annotations.csv"
        pd.DataFrame(records).to_csv(ann_csv, index=False)
        frames_root = tmp / "frames"
        frames_root.mkdir()

        dataset = CricketClipDataset(ann_csv, frames_root, split="train")
        tensor, label, clip_id = dataset[0]
        print(f"Sample tensor shape: {tensor.shape}, label: {label}, clip: {clip_id}")
