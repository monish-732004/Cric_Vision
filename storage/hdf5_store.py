"""HDF5-backed feature store for MobileNetV2 embeddings and pose sequences."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

# HDF5 hierarchy:
#   /{match_id}/{delivery_id}/batter/embeddings       [seq_len, 1280]
#                                    pose_sequence    [seq_len, 33, 3]
#                                    shot_label       string attr
#                                    batting_hand     string attr
#                            /bowler/embeddings       [seq_len, 1280]
#                                    pose_sequence    [seq_len, 33, 3]
#                                    delivery_label   string attr
#                                    bowling_hand     string attr
#                                    release_frame_idx int attr
#                            /visual_features/        scalars
#                            /metadata/               scalars


class CricketFeatureStore:
    """HDF5 store for per-delivery MobileNetV2 embeddings, pose sequences,
    and derived visual features.

    Args:
        hdf5_path: Path to the HDF5 file (created if absent).
        compression: HDF5 compression filter name (e.g. ``"gzip"``).
        compression_opts: Compression level (1–9 for gzip).
        chunk_size: Chunk size along the sequence dimension.
    """

    def __init__(
        self,
        hdf5_path: Path,
        compression: str = "gzip",
        compression_opts: int = 4,
        chunk_size: int = 32,
    ) -> None:
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise ImportError("h5py is required: pip install h5py") from exc

        import h5py as _h5py

        self.hdf5_path = Path(hdf5_path)
        self.hdf5_path.parent.mkdir(parents=True, exist_ok=True)
        self.compression = compression
        self.compression_opts = compression_opts
        self.chunk_size = chunk_size
        self._h5py = _h5py
        logger.info("HDF5 store: %s", self.hdf5_path)

    def _open(self, mode: str = "a"):
        return self._h5py.File(str(self.hdf5_path), mode)

    # ── Write API ─────────────────────────────────────────────────────────────

    def write_delivery(
        self,
        match_id: str,
        delivery_id: str,
        batter_embeddings: np.ndarray,
        batter_pose: np.ndarray,
        bowler_embeddings: np.ndarray,
        bowler_pose: np.ndarray,
        shot_label: str,
        delivery_label: str,
        batting_hand: str = "right",
        bowling_hand: str = "right",
        release_frame_idx: int = -1,
        visual_features: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        """Write embeddings and pose sequences for one delivery.

        Args:
            batter_embeddings: float32 array [seq_len, 1280].
            batter_pose:       float32 array [seq_len, 33, 3].
            bowler_embeddings: float32 array [seq_len, 1280].
            bowler_pose:       float32 array [seq_len, 33, 3].
            visual_features:   Optional dict of scalar biomechanical features.
            metadata:          Optional dict with match_format, surface, etc.
        """
        seq = batter_embeddings.shape[0]
        comp_kw = dict(compression=self.compression, compression_opts=self.compression_opts)
        chunk_kw = lambda arr: {"chunks": (min(self.chunk_size, arr.shape[0]),) + arr.shape[1:]}

        with self._open("a") as f:
            grp = f.require_group(f"{match_id}/{delivery_id}")

            # Batter
            bat = grp.require_group("batter")
            self._write_dataset(bat, "embeddings", batter_embeddings, comp_kw, chunk_kw(batter_embeddings))
            self._write_dataset(bat, "pose_sequence", batter_pose, comp_kw, chunk_kw(batter_pose))
            bat.attrs["shot_label"] = shot_label
            bat.attrs["batting_hand"] = batting_hand

            # Bowler
            bwl = grp.require_group("bowler")
            self._write_dataset(bwl, "embeddings", bowler_embeddings, comp_kw, chunk_kw(bowler_embeddings))
            self._write_dataset(bwl, "pose_sequence", bowler_pose, comp_kw, chunk_kw(bowler_pose))
            bwl.attrs["delivery_label"] = delivery_label
            bwl.attrs["bowling_hand"] = bowling_hand
            bwl.attrs["release_frame_idx"] = release_frame_idx

            # Visual features
            if visual_features:
                vf = grp.require_group("visual_features")
                for k, v in visual_features.items():
                    if v is not None:
                        vf.attrs[k] = float(v)

            # Metadata
            if metadata:
                md = grp.require_group("metadata")
                for k, v in metadata.items():
                    md.attrs[k] = str(v) if not isinstance(v, (int, float)) else v

        logger.debug("Wrote delivery %s/%s to HDF5.", match_id, delivery_id)

    @staticmethod
    def _write_dataset(grp, name: str, data: np.ndarray, comp_kw: dict, chunk_kw: dict) -> None:
        if name in grp:
            del grp[name]
        grp.create_dataset(name, data=data, **comp_kw, **chunk_kw)

    # ── Read API ──────────────────────────────────────────────────────────────

    def get_sequence(
        self,
        match_id: str,
        delivery_id: str,
        role: str = "batter",
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Stream embeddings and pose for one delivery.

        Args:
            role: ``"batter"`` or ``"bowler"``.

        Returns:
            (embeddings_tensor [T, 1280], pose_tensor [T, 33, 3], label_str)
        """
        with self._open("r") as f:
            path = f"{match_id}/{delivery_id}/{role}"
            if path not in f:
                raise KeyError(f"Path not found in HDF5: {path}")
            grp = f[path]
            emb = torch.from_numpy(grp["embeddings"][:].astype(np.float32))
            pose = torch.from_numpy(grp["pose_sequence"][:].astype(np.float32))
            label_key = "shot_label" if role == "batter" else "delivery_label"
            label = grp.attrs.get(label_key, "unknown")
        return emb, pose, str(label)

    def list_deliveries(self, match_id: Optional[str] = None) -> list[tuple[str, str]]:
        """Return list of (match_id, delivery_id) pairs present in the store."""
        result = []
        with self._open("r") as f:
            if match_id:
                if match_id not in f:
                    return []
                for del_id in f[match_id]:
                    result.append((match_id, del_id))
            else:
                for m_id in f:
                    for del_id in f[m_id]:
                        result.append((m_id, del_id))
        return result

    # ── Export to Parquet ─────────────────────────────────────────────────────

    def export_to_parquet(self, output_path: Path) -> None:
        """Export all visual features and labels to a flat Parquet file.

        One row per delivery; embeddings are summarised as mean/std vectors.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        rows = []
        with self._open("r") as f:
            for match_id in f:
                for delivery_id in f[match_id]:
                    grp = f[match_id][delivery_id]
                    row: dict = {"match_id": match_id, "delivery_id": delivery_id}

                    for role in ("batter", "bowler"):
                        if role not in grp:
                            continue
                        r = grp[role]
                        emb = r["embeddings"][:]
                        row[f"{role}_emb_mean"] = emb.mean(0).tolist()
                        row[f"{role}_emb_std"] = emb.std(0).tolist()
                        lk = "shot_label" if role == "batter" else "delivery_label"
                        row[f"{role}_label"] = r.attrs.get(lk, "")
                        row[f"{role}_hand"] = r.attrs.get("batting_hand" if role == "batter" else "bowling_hand", "")

                    if "visual_features" in grp:
                        for k, v in grp["visual_features"].attrs.items():
                            row[f"vf_{k}"] = v

                    if "metadata" in grp:
                        for k, v in grp["metadata"].attrs.items():
                            row[f"meta_{k}"] = v

                    rows.append(row)

        df = pd.DataFrame(rows)
        df.to_parquet(str(output_path), index=False)
        logger.info("Exported %d delivery rows to Parquet: %s", len(df), output_path)


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory() as tmp:
        store_path = Path(tmp) / "features.h5"
        store = CricketFeatureStore(store_path)

        seq_len = 30
        for i in range(3):
            store.write_delivery(
                match_id="M001",
                delivery_id=f"M001_inn1_ov{i}_b1",
                batter_embeddings=rng.random((seq_len, 1280)).astype(np.float32),
                batter_pose=rng.random((seq_len, 33, 3)).astype(np.float32),
                bowler_embeddings=rng.random((seq_len, 1280)).astype(np.float32),
                bowler_pose=rng.random((seq_len, 33, 3)).astype(np.float32),
                shot_label="cover_drive",
                delivery_label="outswing",
                visual_features={"foot_spread": 0.42, "stride_length": 0.55, "head_stability": 0.01},
                metadata={"match_format": "T20", "surface": "dry", "split": "train"},
            )

        emb, pose, label = store.get_sequence("M001", "M001_inn1_ov0_b1", "batter")
        print(f"Embeddings: {emb.shape}, pose: {pose.shape}, label: {label}")

        deliveries = store.list_deliveries("M001")
        print(f"Deliveries in store: {deliveries}")

        parquet_path = Path(tmp) / "features.parquet"
        store.export_to_parquet(parquet_path)
        df = pd.read_parquet(str(parquet_path))
        print(f"Parquet shape: {df.shape}")

    print("hdf5_store demo OK.")
