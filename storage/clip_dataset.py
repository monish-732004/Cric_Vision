"""PyTorch Dataset integrating LMDB frames, HDF5 embeddings, and MongoDB annotations."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

SHOT_CLASSES = [
    "cover_drive", "defensive", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight_drive", "sweep",
]
DELIVERY_CLASSES = [
    "outswing", "inswing", "off_spin", "leg_spin",
    "yorker", "bouncer", "slower_ball", "seam_straight",
]

# Horizontal flip label remapping (right-handed batter)
_FLIP_MAP_BATTING: dict[str, str] = {
    "cover_drive": "straight_drive",
    "straight_drive": "cover_drive",
    "square_cut": "late_cut",
    "late_cut": "square_cut",
}
_FLIP_MAP_BOWLING: dict[str, str] = {
    "outswing": "inswing",
    "inswing": "outswing",
}


def _apply_flip_map(label: str, flip_map: dict[str, str]) -> str:
    return flip_map.get(label, label)


class CricketClipDataset(Dataset):
    """Dataset that unifies LMDB raw frames, HDF5 embeddings, and MongoDB clips.

    Args:
        lmdb_path: Path to LMDB environment.
        hdf5_path: Path to HDF5 feature store.
        annotation_db: Connected :class:`AnnotationDB` instance.
        task: ``"batting"`` or ``"bowling"``.
        split: ``"train"`` / ``"val"`` / ``"test"``.
        max_seq_len: Frames per clip (pad / sample to this).
        resize: (H, W) frame size.
        config: Dataset section of config.yaml (augmentation params).
        label_flip_map: Dict with ``batting`` and ``bowling`` remapping dicts.
    """

    def __init__(
        self,
        lmdb_path: Path,
        hdf5_path: Path,
        annotation_db,  # AnnotationDB — not imported at top level to allow stub
        task: str = "batting",
        split: str = "train",
        max_seq_len: int = 30,
        resize: tuple[int, int] = (224, 224),
        config: Optional[dict] = None,
        label_flip_map: Optional[dict] = None,
    ) -> None:
        from storage.lmdb_store import CricketFrameStore
        from storage.hdf5_store import CricketFeatureStore

        self.task = task
        self.split = split
        self.max_seq_len = max_seq_len
        self.resize = resize
        self.label_key = "shot_label" if task == "batting" else "delivery_label"
        self.classes = SHOT_CLASSES if task == "batting" else DELIVERY_CLASSES
        self.label_map = {c: i for i, c in enumerate(self.classes)}

        cfg = config or {}
        self.aug_flip_prob = float(cfg.get("horizontal_flip_prob", 0.5))
        self.brightness_jitter = float(cfg.get("brightness_jitter", 0.2))
        self.temporal_dropout = float(cfg.get("temporal_dropout_rate", 0.2))
        self.pose_noise_sigma = float(cfg.get("pose_noise_sigma", 0.005))

        flip_cfg = label_flip_map or {}
        self.flip_map_batting = flip_cfg.get("batting", _FLIP_MAP_BATTING)
        self.flip_map_bowling = flip_cfg.get("bowling", _FLIP_MAP_BOWLING)

        self.lmdb = CricketFrameStore(lmdb_path, readonly=True)
        self.hdf5 = CricketFeatureStore(hdf5_path)

        # Fetch clip list from MongoDB (or stub)
        self.clips = annotation_db.get_train_split_clips(task) if split == "train" else \
            annotation_db.export_to_dataframe(split, task).to_dict("records")
        self.clips = [c for c in self.clips if c.get(self.label_key)]
        logger.info(
            "CricketClipDataset[%s/%s] — %d clips loaded.", split, task, len(self.clips)
        )

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        doc = self.clips[idx]
        match_id = doc["match_id"]
        delivery_id = doc["delivery_id"]
        label_str = doc.get(self.label_key, "")
        batting_hand = doc.get("batting_hand", "right")
        match_format = doc.get("match_format", "T20")

        # ── Raw frames from LMDB ─────────────────────────────────────────────
        keys = self.lmdb.get_delivery_keys(match_id, delivery_id)
        frames_tensor = self._load_frames(keys, batting_hand, label_str)
        label_str_aug = label_str  # may be modified by flip

        # ── Embeddings + pose from HDF5 ──────────────────────────────────────
        role = "batter" if self.task == "batting" else "bowler"
        try:
            emb, pose, _ = self.hdf5.get_sequence(match_id, delivery_id, role)
            emb = self._pad_or_sample(emb, self.max_seq_len, dim=0)
            pose = self._pad_or_sample(pose, self.max_seq_len, dim=0)
        except KeyError:
            emb = torch.zeros(self.max_seq_len, 1280)
            pose = torch.zeros(self.max_seq_len, 33, 3)

        # Augment pose landmarks with Gaussian noise during training
        if self.split == "train":
            pose = self._augment_pose(pose)

        label_idx = self.label_map.get(label_str_aug, 0)
        return {
            "frames": frames_tensor,
            "embeddings": emb.float(),
            "pose": pose.float(),
            "label": torch.tensor(label_idx, dtype=torch.long),
            "delivery_id": delivery_id,
            "batting_hand": batting_hand,
            "match_format": match_format,
        }

    # ── Frame loading ─────────────────────────────────────────────────────────

    def _load_frames(
        self,
        keys: list[bytes],
        batting_hand: str,
        label_str: str,
    ) -> torch.Tensor:
        import cv2
        from storage.lmdb_store import _decode_value

        if not keys:
            return torch.zeros(self.max_seq_len, 3, *self.resize)

        # Temporal jitter: randomly drop frames
        if self.split == "train" and self.temporal_dropout > 0:
            n_drop = max(0, int(len(keys) * self.temporal_dropout))
            if n_drop > 0 and len(keys) > n_drop + 1:
                drop_set = set(random.sample(range(len(keys)), n_drop))
                keys = [k for i, k in enumerate(keys) if i not in drop_set]

        # Sample / pad to max_seq_len
        if len(keys) >= self.max_seq_len:
            idx = np.linspace(0, len(keys) - 1, self.max_seq_len, dtype=int)
            keys = [keys[i] for i in idx]

        do_flip = self.split == "train" and random.random() < self.aug_flip_prob

        tensors = []
        with self.lmdb._env.begin(write=False) as txn:
            for key in keys:
                blob = txn.get(key)
                if blob is None:
                    tensors.append(torch.zeros(3, *self.resize))
                    continue
                frame, _ = _decode_value(blob)
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, self.resize)
                if do_flip:
                    img = np.fliplr(img).copy()
                if self.split == "train":
                    img = self._brightness_jitter(img)
                t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
                t = TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)
                tensors.append(t)

        while len(tensors) < self.max_seq_len:
            tensors.append(torch.zeros(3, *self.resize))

        return torch.stack(tensors[: self.max_seq_len])

    def _brightness_jitter(self, img: np.ndarray) -> np.ndarray:
        factor = 1.0 + random.uniform(-self.brightness_jitter, self.brightness_jitter)
        return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    def _augment_pose(self, pose: torch.Tensor) -> torch.Tensor:
        """Add visibility-weighted Gaussian noise to pose landmarks."""
        noise = torch.randn_like(pose) * self.pose_noise_sigma
        return pose + noise

    @staticmethod
    def _pad_or_sample(t: torch.Tensor, target: int, dim: int = 0) -> torch.Tensor:
        n = t.shape[dim]
        if n == target:
            return t
        if n > target:
            idx = np.linspace(0, n - 1, target, dtype=int)
            return t[idx]
        pad_shape = list(t.shape)
        pad_shape[dim] = target - n
        pad = torch.zeros(pad_shape, dtype=t.dtype)
        return torch.cat([t, pad], dim=dim)

    # ── Utility methods ───────────────────────────────────────────────────────

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights."""
        counts = [0] * len(self.classes)
        for doc in self.clips:
            lbl = doc.get(self.label_key, "")
            idx = self.label_map.get(lbl, -1)
            if 0 <= idx < len(counts):
                counts[idx] += 1
        weights = torch.ones(len(counts))
        total = sum(counts)
        for i, cnt in enumerate(counts):
            if cnt > 0:
                weights[i] = total / (len(counts) * cnt)
        return weights

    def get_subgroup_indices(self, subgroup: str, value: str) -> list[int]:
        """Return indices where ``clip[subgroup] == value``."""
        return [i for i, doc in enumerate(self.clips) if str(doc.get(subgroup, "")) == value]


if __name__ == "__main__":
    import sys
    import tempfile

    # Ensure project root is on sys.path when running this file directly
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    logging.basicConfig(level=logging.INFO)

    # Build synthetic LMDB + HDF5 stores and a stub AnnotationDB
    from storage.lmdb_store import CricketFrameStore
    from storage.hdf5_store import CricketFeatureStore
    from storage.annotation_db import AnnotationDB

    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        lmdb_path = tmp / "lmdb"
        hdf5_path = tmp / "features.h5"

        # Populate LMDB
        store = CricketFrameStore(lmdb_path, map_size_gb=0.05)
        for i in range(10):
            frame = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            store.write_frame(frame, {
                "match_id": "M001", "delivery_id": "M001_inn1_ov0_b0",
                "frame_idx": i, "timestamp_ms": i * 40,
                "batter_id": "p1", "bowler_id": "p2",
                "batter_bbox": {}, "bowler_bbox": {},
                "batter_pose_landmarks": [], "bowler_pose_landmarks": [],
                "shot_label": "cover_drive", "delivery_label": "outswing",
                "match_format": "T20", "batting_hand": "right", "bowling_hand": "right",
                "over_phase": "powerplay", "pitch_condition": "dry",
            })
        store.finalize()
        store.close()

        # Populate HDF5
        hdf5 = CricketFeatureStore(hdf5_path)
        hdf5.write_delivery(
            "M001", "M001_inn1_ov0_b0",
            batter_embeddings=rng.random((10, 1280)).astype(np.float32),
            batter_pose=rng.random((10, 33, 3)).astype(np.float32),
            bowler_embeddings=rng.random((10, 1280)).astype(np.float32),
            bowler_pose=rng.random((10, 33, 3)).astype(np.float32),
            shot_label="cover_drive", delivery_label="outswing",
        )

        # Stub AnnotationDB
        db = AnnotationDB()
        db.connect()
        db.insert_delivery({
            "match_id": "M001", "delivery_id": "M001_inn1_ov0_b0",
            "shot_label": "cover_drive", "delivery_label": "outswing",
            "batter_id": "p1", "bowler_id": "p2",
            "batting_hand": "right", "bowling_hand": "right",
            "match_format": "T20", "split": "train",
            "confidence_score": 0.95, "annotator_id": "auto",
            "annotation_timestamp": "2026-10-12T00:00:00Z", "is_verified": False,
        })

        dataset = CricketClipDataset(
            lmdb_path=lmdb_path,
            hdf5_path=hdf5_path,
            annotation_db=db,
            task="batting",
            split="train",
            max_seq_len=30,
        )
        print(f"Dataset length: {len(dataset)}")
        item = dataset[0]
        print(f"frames: {item['frames'].shape}, emb: {item['embeddings'].shape}, "
              f"pose: {item['pose'].shape}, label: {item['label']}")
        weights = dataset.get_class_weights()
        print(f"Class weights shape: {weights.shape}")
        left_idx = dataset.get_subgroup_indices("batting_hand", "left")
        print(f"Left-handed indices: {left_idx}")
        # Close LMDB before temp dir cleanup (Windows file-lock)
        dataset.lmdb.close()

    print("clip_dataset demo OK.")
