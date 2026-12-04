"""ByteTrack-based player tracking with role assignment."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Crease region as fraction of frame (approximate)
_CREASE_X_FRAC = (0.3, 0.7)
_CREASE_Y_FRAC = (0.5, 0.9)
_RUNUP_Y_FRAC = (0.0, 0.4)


def _bbox_center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _in_region(cx: float, cy: float, w: int, h: int, xf: tuple, yf: tuple) -> bool:
    return xf[0] * w <= cx <= xf[1] * w and yf[0] * h <= cy <= yf[1] * h


class PlayerTracker:
    """Wraps ByteTrack (via supervision) for consistent player track IDs."""

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
    ) -> None:
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self._tracker = None

    def _init_tracker(self) -> None:
        try:
            import supervision as sv  # type: ignore

            self._tracker = sv.ByteTracker(
                track_thresh=self.track_thresh,
                match_thresh=self.match_thresh,
            )
            logger.info("ByteTracker initialised via supervision.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("supervision/ByteTrack not available (%s) — stub tracker active.", exc)
            self._tracker = None

    def track_video(
        self,
        video_path: Path,
        detections: dict[int, dict[str, Any]],
    ) -> dict[int, list[dict[str, Any]]]:
        """Assign consistent track IDs to each detected player across frames.

        Args:
            video_path: Path to the source video (used for frame dimensions).
            detections: Output of CricketDetector.detect_video().

        Returns:
            {frame_idx: [{"track_id": int, "bbox": [...], "role": str}]}
        """
        self._init_tracker()

        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        cap.release()

        tracked: dict[int, list[dict[str, Any]]] = {}

        for frame_idx in sorted(detections.keys()):
            players = detections[frame_idx].get("players", [])

            if self._tracker is not None:
                frame_tracked = self._bytetrack_update(players, frame_idx, w, h)
            else:
                frame_tracked = self._stub_track(players, frame_idx, w, h)

            tracked[frame_idx] = frame_tracked

        return tracked

    def _bytetrack_update(
        self,
        players: list[dict],
        frame_idx: int,
        w: int,
        h: int,
    ) -> list[dict[str, Any]]:
        import supervision as sv
        import numpy as np_

        if not players:
            return []

        xyxy = np_.array([p["bbox"] for p in players], dtype=np_.float32)
        confs = np_.array([p["confidence"] for p in players], dtype=np_.float32)
        class_ids = np_.zeros(len(players), dtype=int)

        det = sv.Detections(xyxy=xyxy, confidence=confs, class_id=class_ids)
        tracks = self._tracker.update_with_detections(det)

        result = []
        for i in range(len(tracks)):
            bbox = tracks.xyxy[i].tolist()
            track_id = int(tracks.tracker_id[i])
            cx, cy = _bbox_center(bbox)
            role = self._assign_role(cx, cy, w, h, frame_idx)
            result.append({"track_id": track_id, "bbox": bbox, "role": role})
        return result

    def _stub_track(
        self,
        players: list[dict],
        frame_idx: int,
        w: int,
        h: int,
    ) -> list[dict[str, Any]]:
        result = []
        for i, p in enumerate(players):
            cx, cy = _bbox_center(p["bbox"])
            role = self._assign_role(cx, cy, w, h, frame_idx)
            result.append({"track_id": i, "bbox": p["bbox"], "role": role})
        return result

    @staticmethod
    def _assign_role(cx: float, cy: float, w: int, h: int, frame_idx: int) -> str:
        if _in_region(cx, cy, w, h, _CREASE_X_FRAC, _CREASE_Y_FRAC):
            return "batter"
        if _in_region(cx, cy, w, h, _CREASE_X_FRAC, _RUNUP_Y_FRAC) and frame_idx < 30:
            return "bowler"
        return "fielder"

    def visualize_tracking(
        self,
        video_path: Path,
        tracked: dict[int, list[dict[str, Any]]],
        output_path: Path,
        max_frames: int = 300,
    ) -> None:
        """Overlay tracked bounding boxes and save a sample clip."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

        role_colors = {
            "batter": (0, 255, 0),
            "bowler": (0, 0, 255),
            "fielder": (255, 255, 0),
            "wicketkeeper": (255, 0, 255),
            "unknown": (128, 128, 128),
        }

        frame_idx = 0
        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            for trk in tracked.get(frame_idx, []):
                x1, y1, x2, y2 = [int(v) for v in trk["bbox"]]
                color = role_colors.get(trk["role"], (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{trk['role']}#{trk['track_id']}",
                    (x1, max(y1 - 5, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )
            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        logger.info("Saved tracking visualisation: %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tracker = PlayerTracker()
    dummy_detections = {
        i: {
            "players": [
                {"bbox": [200, 300, 350, 720], "confidence": 0.9},
                {"bbox": [600, 300, 750, 720], "confidence": 0.85},
            ],
            "ball": None,
        }
        for i in range(10)
    }

    class _FakeVideo:  # noqa: D101
        pass

    tracked = tracker._stub_track(
        dummy_detections[0]["players"], frame_idx=0, w=1280, h=720
    )
    print("Tracked frame 0:", tracked)
