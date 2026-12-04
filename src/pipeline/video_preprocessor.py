"""Video frame extraction and clip-tensor construction."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VideoPreprocessor:
    """Extracts frames from video files and builds clip tensors for the classifier."""

    def __init__(self, resize: tuple[int, int] = (224, 224)) -> None:
        self.resize = resize

    def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        sample_rate: int = 5,
        clip_id: Optional[str] = None,
    ) -> int:
        """Extract every *sample_rate*-th frame from *video_path* into *output_dir*.

        Returns the number of frames saved.
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if clip_id is None:
            clip_id = video_path.stem

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return 0

        frame_idx = 0
        saved = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_rate == 0:
                out_path = output_dir / f"{clip_id}_{saved:04d}.jpg"
                try:
                    cv2.imwrite(str(out_path), frame)
                    saved += 1
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping frame %d — %s", frame_idx, exc)
            frame_idx += 1

        cap.release()
        logger.info("Extracted %d frames from %s", saved, video_path.name)
        return saved

    def build_clip_tensor(
        self,
        frame_dir: Path,
        clip_id: str,
        sequence_length: int = 30,
        resize: Optional[tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Load frames for *clip_id* from *frame_dir* and return a (T, C, H, W) tensor.

        Pads with zeros if fewer than *sequence_length* frames exist; samples
        uniformly if more frames exist.
        """
        frame_dir = Path(frame_dir)
        resize = resize or self.resize

        paths = sorted(frame_dir.glob(f"{clip_id}_*.jpg"))
        if not paths:
            logger.warning("No frames found for clip_id=%s in %s", clip_id, frame_dir)
            return torch.zeros(sequence_length, 3, *resize)

        # Sample or pad to sequence_length
        if len(paths) >= sequence_length:
            indices = np.linspace(0, len(paths) - 1, sequence_length, dtype=int)
            selected = [paths[i] for i in indices]
        else:
            selected = list(paths)

        frames = []
        for p in selected:
            img = cv2.imread(str(p))
            if img is None:
                logger.warning("Corrupted frame, substituting zeros: %s", p)
                frames.append(torch.zeros(3, *resize))
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, resize)
            t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            t = TF.normalize(t, _IMAGENET_MEAN, _IMAGENET_STD)
            frames.append(t)

        # Pad if needed
        while len(frames) < sequence_length:
            frames.append(torch.zeros(3, *resize))

        tensor = torch.stack(frames)  # (T, C, H, W)
        logger.debug("Clip %s → tensor shape %s", clip_id, tuple(tensor.shape))
        return tensor

    def segment_by_delivery(
        self,
        video_path: Path,
        timestamp_csv: Path,
        output_dir: Path,
    ) -> list[Path]:
        """Slice a video into per-delivery clips using a timestamp CSV.

        CSV format: delivery_id, start_sec, end_sec
        Returns list of output clip paths.
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.read_csv(timestamp_csv)
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

        out_paths: list[Path] = []
        for _, row in df.iterrows():
            delivery_id = str(row["delivery_id"])
            start_frame = int(row["start_sec"] * fps)
            end_frame = int(row["end_sec"] * fps)
            out_path = output_dir / f"{delivery_id}.mp4"

            cap = cv2.VideoCapture(str(video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = None
            f = start_frame
            while f <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
                writer.write(frame)
                f += 1
            cap.release()
            if writer:
                writer.release()
            out_paths.append(out_path)
            logger.info("Saved delivery clip: %s", out_path.name)

        return out_paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import tempfile, os

    vp = VideoPreprocessor(resize=(224, 224))

    # Synthetic demo: create a dummy frame directory and build a clip tensor
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        # Write 15 dummy frames
        for i in range(15):
            dummy = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / f"demo_{i:04d}.jpg"), dummy)
        tensor = vp.build_clip_tensor(tmp_path, "demo", sequence_length=30)
        print(f"Clip tensor shape: {tensor.shape}")  # (30, 3, 224, 224)
