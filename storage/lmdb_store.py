"""LMDB-backed frame store and PyTorch Dataset for cricket clips.

Key schema: ``{match_id}_{delivery_id}_{frame_idx:06d}``
Each key maps to a two-part binary blob:
  [8-byte uint64 jpeg_len][JPEG bytes][JSON metadata bytes]
"""
from __future__ import annotations

import io
import json
import logging
import struct
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode_value(frame: np.ndarray, meta: dict, jpeg_quality: int = 90) -> bytes:
    """Pack a JPEG-compressed frame and JSON metadata into a single bytes blob."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    jpeg_bytes = buf.tobytes()
    meta_bytes = json.dumps(meta, default=str).encode("utf-8")
    header = struct.pack(">Q", len(jpeg_bytes))
    return header + jpeg_bytes + meta_bytes


def _decode_value(blob: bytes) -> tuple[np.ndarray, dict]:
    """Unpack a blob into (BGR frame, metadata dict)."""
    jpeg_len = struct.unpack(">Q", blob[:8])[0]
    jpeg_bytes = blob[8: 8 + jpeg_len]
    meta_bytes = blob[8 + jpeg_len:]
    frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    meta = json.loads(meta_bytes.decode("utf-8"))
    return frame, meta


def _frame_key(match_id: str, delivery_id: str, frame_idx: int) -> bytes:
    return f"{match_id}_{delivery_id}_{frame_idx:06d}".encode("utf-8")


# ── CricketFrameStore ─────────────────────────────────────────────────────────

class CricketFrameStore:
    """LMDB-backed store for raw cricket video frames with metadata.

    Args:
        lmdb_path: Directory path for the LMDB environment.
        map_size_gb: Maximum LMDB map size in gigabytes.
        write_batch_size: Number of frames to buffer before flushing.
        jpeg_quality: JPEG compression quality [0–100].
        readonly: Open in read-only mode (no writes).
    """

    def __init__(
        self,
        lmdb_path: Path,
        map_size_gb: float = 200.0,
        write_batch_size: int = 1000,
        jpeg_quality: int = 90,
        readonly: bool = False,
    ) -> None:
        try:
            import lmdb  # type: ignore
        except ImportError as exc:
            raise ImportError("lmdb is required: pip install lmdb") from exc

        import lmdb as _lmdb

        self.lmdb_path = Path(lmdb_path)
        self.lmdb_path.mkdir(parents=True, exist_ok=True)
        self.write_batch_size = write_batch_size
        self.jpeg_quality = jpeg_quality

        map_size = int(map_size_gb * (1024 ** 3))
        self._env = _lmdb.open(
            str(self.lmdb_path),
            map_size=map_size,
            readonly=readonly,
            lock=not readonly,
            meminit=False,
            map_async=True,
        )
        self._write_buffer: list[tuple[bytes, bytes]] = []
        logger.info("LMDB store opened: %s (map_size=%.0f GB)", self.lmdb_path, map_size_gb)

    # ── Write API ─────────────────────────────────────────────────────────────

    def write_frame(
        self,
        frame: np.ndarray,
        meta: dict,
        flush: bool = False,
    ) -> None:
        """Buffer a single frame + metadata; flush when buffer is full."""
        key = _frame_key(meta["match_id"], meta["delivery_id"], meta["frame_idx"])
        value = _encode_value(frame, meta, self.jpeg_quality)
        self._write_buffer.append((key, value))
        if flush or len(self._write_buffer) >= self.write_batch_size:
            self._flush()

    def _flush(self) -> None:
        if not self._write_buffer:
            return
        with self._env.begin(write=True) as txn:
            for key, value in self._write_buffer:
                txn.put(key, value)
        logger.debug("Flushed %d frames to LMDB.", len(self._write_buffer))
        self._write_buffer.clear()

    def finalize(self) -> None:
        """Flush any remaining buffered frames."""
        self._flush()
        logger.info("LMDB write finalized.")

    # ── Read API ──────────────────────────────────────────────────────────────

    def read_frame(
        self,
        match_id: str,
        delivery_id: str,
        frame_idx: int,
    ) -> tuple[np.ndarray, dict]:
        """Read a single frame and its metadata."""
        key = _frame_key(match_id, delivery_id, frame_idx)
        with self._env.begin(write=False) as txn:
            blob = txn.get(key)
        if blob is None:
            raise KeyError(f"Frame not found: {key.decode()}")
        return _decode_value(blob)

    def get_delivery_keys(self, match_id: str, delivery_id: str) -> list[bytes]:
        """Return all LMDB keys for a given delivery, sorted by frame index."""
        prefix = f"{match_id}_{delivery_id}_".encode("utf-8")
        keys = []
        with self._env.begin(write=False) as txn:
            cursor = txn.cursor()
            cursor.set_range(prefix)
            for key, _ in cursor:
                if not key.startswith(prefix):
                    break
                keys.append(key)
        return keys

    def export_clip_frames(
        self,
        match_id: str,
        delivery_id: str,
        output_dir: Path,
    ) -> int:
        """Extract all frames of a delivery to disk as JPEG files.

        Returns the number of frames exported.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        keys = self.get_delivery_keys(match_id, delivery_id)
        exported = 0
        with self._env.begin(write=False) as txn:
            for key in keys:
                blob = txn.get(key)
                if blob is None:
                    continue
                frame, meta = _decode_value(blob)
                fname = output_dir / f"{key.decode()}.jpg"
                cv2.imwrite(str(fname), frame)
                exported += 1
        logger.info("Exported %d frames for delivery %s → %s", exported, delivery_id, output_dir)
        return exported

    def __len__(self) -> int:
        with self._env.begin() as txn:
            return txn.stat()["entries"]

    def close(self) -> None:
        self._flush()
        self._env.close()

    def __enter__(self) -> "CricketFrameStore":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ── CricketFrameDataset ───────────────────────────────────────────────────────

class CricketFrameDataset(Dataset):
    """PyTorch Dataset that reads clip sequences directly from LMDB.

    Args:
        lmdb_path: Path to the LMDB environment.
        clip_index: List of (match_id, delivery_id) tuples to include.
        task: ``"batting"`` or ``"bowling"``.
        seq_len: Number of frames per clip (pad / sample to this length).
        resize: (H, W) for frame tensors.
        split: ``"train"`` / ``"val"`` / ``"test"``; train applies augmentation.
        label_map: Dict mapping label string → int class index.
    """

    def __init__(
        self,
        lmdb_path: Path,
        clip_index: list[tuple[str, str]],
        task: str = "batting",
        seq_len: int = 30,
        resize: tuple[int, int] = (224, 224),
        split: str = "train",
        label_map: Optional[dict[str, int]] = None,
    ) -> None:
        self.store = CricketFrameStore(lmdb_path, readonly=True)
        self.clip_index = clip_index
        self.task = task
        self.seq_len = seq_len
        self.resize = resize
        self.split = split
        self.label_key = "shot_label" if task == "batting" else "delivery_label"
        self.label_map = label_map or {}
        logger.info(
            "CricketFrameDataset[%s/%s] — %d clips", split, task, len(clip_index)
        )

    def __len__(self) -> int:
        return len(self.clip_index)

    def __getitem__(self, idx: int) -> dict:
        match_id, delivery_id = self.clip_index[idx]
        keys = self.store.get_delivery_keys(match_id, delivery_id)

        if not keys:
            return self._empty_item(delivery_id)

        # Sample / pad to seq_len
        if len(keys) >= self.seq_len:
            indices = np.linspace(0, len(keys) - 1, self.seq_len, dtype=int)
            selected_keys = [keys[i] for i in indices]
        else:
            selected_keys = keys

        frames, meta = [], {}
        with self.store._env.begin(write=False) as txn:
            for key in selected_keys:
                blob = txn.get(key)
                if blob is None:
                    frames.append(None)
                    continue
                frame, meta = _decode_value(blob)
                frames.append(frame)

        # Augmentation flag
        do_flip = self.split == "train" and np.random.random() < 0.5

        tensors = []
        for frame in frames:
            t = self._frame_to_tensor(frame, do_flip)
            tensors.append(t)
        while len(tensors) < self.seq_len:
            tensors.append(torch.zeros(3, *self.resize))

        clip_tensor = torch.stack(tensors[: self.seq_len])  # (T, C, H, W)

        label_str = meta.get(self.label_key) or "unknown"
        label_idx = self.label_map.get(label_str, 0)
        if do_flip:
            label_idx = self._flip_label(label_idx, meta.get("batting_hand", "right"))

        return {
            "frames": clip_tensor,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "delivery_id": delivery_id,
            "batting_hand": meta.get("batting_hand", "right"),
            "match_format": meta.get("match_format", "T20"),
        }

    def _frame_to_tensor(
        self,
        frame: Optional[np.ndarray],
        flip: bool = False,
    ) -> torch.Tensor:
        if frame is None:
            return torch.zeros(3, *self.resize)
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.resize)
        if flip:
            img = np.fliplr(img).copy()
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)

    def _flip_label(self, label_idx: int, batting_hand: str) -> int:
        # Default identity — real flip map wired in CricketClipDataset
        return label_idx

    def _empty_item(self, delivery_id: str) -> dict:
        return {
            "frames": torch.zeros(self.seq_len, 3, *self.resize),
            "label": torch.tensor(0, dtype=torch.long),
            "delivery_id": delivery_id,
            "batting_hand": "right",
            "match_format": "T20",
        }

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency weights for cross-entropy loss."""
        counts: dict[int, int] = {}
        for match_id, delivery_id in self.clip_index:
            keys = self.store.get_delivery_keys(match_id, delivery_id)
            if not keys:
                continue
            with self.store._env.begin() as txn:
                blob = txn.get(keys[0])
            if blob is None:
                continue
            _, meta = _decode_value(blob)
            lbl = self.label_map.get(meta.get(self.label_key, ""), 0)
            counts[lbl] = counts.get(lbl, 0) + 1

        if not counts:
            return torch.ones(max(self.label_map.values(), default=0) + 1)
        n_classes = max(counts) + 1
        weights = torch.ones(n_classes)
        total = sum(counts.values())
        for cls, cnt in counts.items():
            weights[cls] = total / (n_classes * cnt)
        return weights

    def get_subgroup_indices(self, subgroup: str, value: str) -> list[int]:
        """Return dataset indices where ``meta[subgroup] == value``."""
        result = []
        for i, (match_id, delivery_id) in enumerate(self.clip_index):
            keys = self.store.get_delivery_keys(match_id, delivery_id)
            if not keys:
                continue
            with self.store._env.begin() as txn:
                blob = txn.get(keys[0])
            if blob is None:
                continue
            _, meta = _decode_value(blob)
            if str(meta.get(subgroup, "")) == value:
                result.append(i)
        return result


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)

    # ignore_cleanup_errors=True avoids Windows file-lock errors on LMDB files
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp) / "lmdb_test"
        store = CricketFrameStore(tmp_path, map_size_gb=0.1, write_batch_size=10)

        # Write 20 synthetic frames for one delivery
        for i in range(20):
            frame = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            meta = {
                "match_id": "M001",
                "delivery_id": "M001_inn1_ov3_b2",
                "frame_idx": i,
                "timestamp_ms": i * 40,
                "batter_id": "player_007",
                "bowler_id": "player_003",
                "batter_bbox": {"x1": 320, "y1": 180, "x2": 410, "y2": 390, "conf": 0.91},
                "bowler_bbox": {"x1": 100, "y1": 160, "x2": 185, "y2": 360, "conf": 0.87},
                "batter_pose_landmarks": [[float(rng.random()) for _ in range(4)] for _ in range(33)],
                "bowler_pose_landmarks": [[float(rng.random()) for _ in range(4)] for _ in range(33)],
                "shot_label": "cover_drive",
                "delivery_label": "outswing",
                "match_format": "T20",
                "batting_hand": "right",
                "bowling_hand": "right",
                "over_phase": "powerplay",
                "pitch_condition": "dry",
            }
            store.write_frame(frame, meta)
        store.finalize()

        # Read back
        frame_back, meta_back = store.read_frame("M001", "M001_inn1_ov3_b2", 5)
        print(f"Read back frame shape: {frame_back.shape}, shot: {meta_back['shot_label']}")

        # Export
        export_dir = Path(tmp) / "exported"
        n = store.export_clip_frames("M001", "M001_inn1_ov3_b2", export_dir)
        print(f"Exported {n} frames.")

        # Close before reopening as readonly for Dataset
        store.close()

        # Dataset
        label_map = {"cover_drive": 0, "defensive": 1}
        dataset = CricketFrameDataset(
            tmp_path,
            clip_index=[("M001", "M001_inn1_ov3_b2")],
            task="batting",
            seq_len=30,
            label_map=label_map,
        )
        item = dataset[0]
        print(f"Dataset item — frames: {item['frames'].shape}, label: {item['label']}")
        dataset.store.close()
    print("lmdb_store demo OK.")
