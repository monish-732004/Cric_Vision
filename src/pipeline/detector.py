"""YOLO-based player and ball detection with interpolation fallback."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CricketDetector:
    """Detects players and the cricket ball in video frames using YOLOv8."""

    def __init__(self, conf_threshold: float = 0.4) -> None:
        self.conf_threshold = conf_threshold
        self._model = None

    def load_model(self, model_path: str = "yolov8m.pt") -> None:
        """Load a YOLOv8 model from *model_path*."""
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(model_path)
            logger.info("YOLO model loaded: %s", model_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load YOLO model (%s) — stub mode active.", exc)
            self._model = None

    def detect_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Run detection on a single frame.

        Returns:
            {"players": [{"bbox": [x1,y1,x2,y2], "confidence": float}],
             "ball": {"bbox": [...], "confidence": float, "interpolated": bool} | None}
        """
        if self._model is None:
            return self._stub_detection(frame)

        results = self._model(frame, conf=self.conf_threshold, verbose=False)[0]
        players = []
        ball = None

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            # COCO: 0=person, treat any small-enough bbox as ball heuristic
            if cls_id == 0:
                players.append({"bbox": xyxy, "confidence": conf})
            elif cls_id == 32:  # sports ball in COCO
                ball = {"bbox": xyxy, "confidence": conf, "interpolated": False}

        return {"players": players, "ball": ball}

    def _stub_detection(self, frame: np.ndarray) -> dict[str, Any]:
        """Return synthetic detections when no model is available."""
        h, w = frame.shape[:2]
        players = [
            {"bbox": [w * 0.2, h * 0.3, w * 0.35, h * 0.9], "confidence": 0.9},
            {"bbox": [w * 0.6, h * 0.3, w * 0.75, h * 0.9], "confidence": 0.85},
        ]
        ball = {"bbox": [w * 0.5, h * 0.5, w * 0.52, h * 0.52], "confidence": 0.7, "interpolated": False}
        return {"players": players, "ball": ball}

    def detect_video(self, video_path: Path) -> dict[int, dict[str, Any]]:
        """Run frame-by-frame detection across an entire video.

        Missing ball detections are filled via linear interpolation.
        Returns {frame_idx: detection_dict}.
        """
        video_path = Path(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error("Cannot open video: %s", video_path)
            return {}

        per_frame: dict[int, dict[str, Any]] = {}
        idx = 0
        no_ball_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            det = self.detect_frame(frame)
            if det["ball"] is None:
                no_ball_frames += 1
            per_frame[idx] = det
            idx += 1

        cap.release()
        logger.info(
            "Detected %d frames; ball missing in %d frames (%.1f%%)",
            idx,
            no_ball_frames,
            100 * no_ball_frames / max(idx, 1),
        )

        per_frame = self._interpolate_ball(per_frame)
        return per_frame

    def _interpolate_ball(
        self, per_frame: dict[int, dict[str, Any]]
    ) -> dict[int, dict[str, Any]]:
        """Linearly interpolate ball bboxes for frames where ball was not detected."""
        frames = sorted(per_frame.keys())
        ball_frames = [f for f in frames if per_frame[f]["ball"] is not None]

        if not ball_frames:
            return per_frame

        for i, f in enumerate(frames):
            if per_frame[f]["ball"] is not None:
                continue
            # Find surrounding known frames
            prev = next((b for b in reversed(ball_frames) if b < f), None)
            nxt = next((b for b in ball_frames if b > f), None)

            if prev is None and nxt is None:
                continue
            if prev is None:
                bbox = per_frame[nxt]["ball"]["bbox"]
            elif nxt is None:
                bbox = per_frame[prev]["ball"]["bbox"]
            else:
                alpha = (f - prev) / (nxt - prev)
                b0 = per_frame[prev]["ball"]["bbox"]
                b1 = per_frame[nxt]["ball"]["bbox"]
                bbox = [b0[j] + alpha * (b1[j] - b0[j]) for j in range(4)]

            per_frame[f]["ball"] = {"bbox": bbox, "confidence": 0.0, "interpolated": True}

        return per_frame


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    detector = CricketDetector(conf_threshold=0.4)
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    result = detector.detect_frame(dummy_frame)
    print("Detection result:", result)
