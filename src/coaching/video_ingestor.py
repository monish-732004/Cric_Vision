"""Video ingestion: crop player from frames using YOLOv8, write to LMDB."""
from __future__ import annotations
import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoIngestor:
    """
    Ingest raw coaching video bytes → cropped player frames.

    Falls back gracefully if ultralytics/YOLO is not installed.
    """

    def __init__(
        self,
        yolo_model_path: str = "yolov8n.pt",
        target_fps: int = 30,
        max_frames: int = 300,
        output_size: Tuple[int, int] = (256, 256),
        yolo_conf: float = 0.4,
        yolo_iou: float = 0.5,
    ) -> None:
        self.yolo_model_path = yolo_model_path
        self.target_fps  = target_fps
        self.max_frames  = max_frames
        self.output_size = output_size
        self.yolo_conf   = yolo_conf
        self.yolo_iou    = yolo_iou
        self._yolo       = None

    def _load_yolo(self):
        if self._yolo is not None:
            return
        try:
            from ultralytics import YOLO
            self._yolo = YOLO(self.yolo_model_path)
        except Exception as exc:
            logger.warning("YOLO unavailable (%s) — returning full frames", exc)

    def _detect_player_box(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self._yolo is None:
            return None
        try:
            results = self._yolo(frame, conf=self.yolo_conf, iou=self.yolo_iou, classes=[0], verbose=False)
            boxes = results[0].boxes
            if boxes is None or len(boxes) == 0:
                return None
            # largest box = primary player
            areas  = [(b[2]-b[0])*(b[3]-b[1]) for b in boxes.xyxy.cpu().numpy()]
            best   = int(np.argmax(areas))
            x1, y1, x2, y2 = [int(v) for v in boxes.xyxy.cpu().numpy()[best]]
            return (x1, y1, x2, y2)
        except Exception:
            return None

    def _crop_and_resize(self, frame: np.ndarray, box: Optional[Tuple[int,int,int,int]]) -> np.ndarray:
        if box is not None:
            x1, y1, x2, y2 = box
            pad = 20
            h, w = frame.shape[:2]
            x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
            frame = frame[y1:y2, x1:x2]
        inter = cv2.INTER_AREA if frame.shape[1] > self.output_size[0] else cv2.INTER_CUBIC
        return cv2.resize(frame, self.output_size, interpolation=inter)

    def ingest(self, video_bytes: bytes, label: str) -> dict:
        """
        Args:
            video_bytes: raw video bytes (from st.file_uploader)
            label: 'pro' or 'student'
        Returns:
            {label, total_frames, fps, duration_seconds, frames, bboxes}
        """
        self._load_yolo()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open uploaded video for label={label}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_step = max(1, int(source_fps / self.target_fps))

        frames: list[np.ndarray] = []
        bboxes: list[Optional[tuple]] = []
        idx = 0
        no_detect = 0

        while len(frames) < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                box = self._detect_player_box(frame_rgb)
                if box is None:
                    no_detect += 1
                cropped = self._crop_and_resize(frame_rgb, box)
                frames.append(cropped.astype(np.float32) / 255.0)
                bboxes.append(box)
            idx += 1

        cap.release()
        Path(tmp_path).unlink(missing_ok=True)

        if not frames:
            raise ValueError(f"No frames extracted from {label} video")

        detect_rate = 1.0 - no_detect / len(frames)
        if detect_rate < 0.5:
            logger.warning("Player detected in only %.0f%% of %s frames", detect_rate * 100, label)

        duration = len(frames) / self.target_fps
        logger.info("Ingested %s: %d frames, %.1fs", label, len(frames), duration)

        return {
            "label":            label,
            "total_frames":     len(frames),
            "fps":              self.target_fps,
            "duration_seconds": duration,
            "frames":           frames,
            "bboxes":           bboxes,
        }
