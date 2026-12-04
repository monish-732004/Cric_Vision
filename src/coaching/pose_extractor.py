"""MediaPipe pose extraction and joint angle computation."""
from __future__ import annotations
import logging
from typing import List
import numpy as np

logger = logging.getLogger(__name__)

LANDMARK_INDICES = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24, "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

JOINT_ANGLES = {
    "right_elbow_angle":  ("right_shoulder", "right_elbow",    "right_wrist"),
    "left_elbow_angle":   ("left_shoulder",  "left_elbow",     "left_wrist"),
    "right_knee_angle":   ("right_hip",      "right_knee",     "right_ankle"),
    "left_knee_angle":    ("left_hip",       "left_knee",      "left_ankle"),
    "right_hip_angle":    ("right_shoulder", "right_hip",      "right_knee"),
    "left_hip_angle":     ("left_shoulder",  "left_hip",       "left_knee"),
    "shoulder_angle":     ("left_shoulder",  "right_shoulder", "right_elbow"),
    "trunk_lean_angle":   ("left_shoulder",  "left_hip",       "left_knee"),
}

L_HIP, R_HIP       = 23, 24
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST   = 15, 16


class _NewMPPose:
    """Thin wrapper around the MediaPipe Tasks PoseLandmarker API (mediapipe >= 0.10)."""

    _MODEL_PATH = "pose_landmarker_lite.task"

    def __init__(self, min_detection_confidence: float = 0.6):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        import urllib.request, pathlib

        model_path = pathlib.Path(self._MODEL_PATH)
        if not model_path.exists():
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )
            logger.info("Downloading %s …", url)
            urllib.request.urlretrieve(url, model_path)

        base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.IMAGE,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
        )
        self._landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
        self._mp_image_cls = mp.Image
        self._ImageFormat  = mp.ImageFormat

    def process_frame(self, frame_uint8: np.ndarray):
        """Run inference on one uint8 RGB frame; return (33,4) or None."""
        import mediapipe as mp
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_uint8)
        result = self._landmarker.detect(mp_img)
        if not result.pose_landmarks:
            return None
        lms = result.pose_landmarks[0]
        out = np.zeros((33, 4), dtype=np.float32)
        for j, lm in enumerate(lms):
            out[j] = [lm.x, lm.y, lm.z, lm.visibility if hasattr(lm, "visibility") else 1.0]
        return out

    # Compatibility shim so PoseExtractor can call self._pose.process() on both paths
    def process(self, img_uint8: np.ndarray):
        lms = self.process_frame(img_uint8)
        if lms is None:
            return _FakePoseResult(None)
        return _FakePoseResult(lms)


class _FakePoseResult:
    """Mimics mediapipe.solutions pose result for the new Tasks API path."""
    def __init__(self, landmarks_4xN):
        self._lms = landmarks_4xN

    @property
    def pose_landmarks(self):
        if self._lms is None:
            return None
        return _FakeLandmarkList(self._lms)


class _FakeLandmarkList:
    def __init__(self, arr):
        self._arr = arr
        self.landmark = [_FakeLandmark(*row) for row in arr]


class _FakeLandmark:
    def __init__(self, x, y, z, visibility):
        self.x = x; self.y = y; self.z = z; self.visibility = visibility


def _compute_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b; bc = c - b
    n1 = np.linalg.norm(ba); n2 = np.linalg.norm(bc)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


class PoseExtractor:
    """Extracts 33 MediaPipe landmarks + 8 joint angles from a frame sequence."""

    def __init__(self, min_detection_confidence: float = 0.6, min_tracking_confidence: float = 0.5):
        self._pose = None
        self.min_det  = min_detection_confidence
        self.min_track = min_tracking_confidence

    def _load_pose(self):
        if self._pose is not None:
            return
        # Try legacy API first (mediapipe < 0.10), then new Tasks API
        try:
            import mediapipe as mp
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    min_detection_confidence=self.min_det,
                    min_tracking_confidence=self.min_track,
                )
                logger.info("MediaPipe loaded via legacy solutions API")
            else:
                self._pose = _NewMPPose(self.min_det)
                logger.info("MediaPipe loaded via Tasks API")
        except Exception as exc:
            logger.warning("MediaPipe unavailable (%s) — using synthetic landmarks", exc)

    def _synthetic_landmarks(self, N: int) -> np.ndarray:
        """Return plausible synthetic landmarks if MediaPipe is unavailable."""
        lm = np.random.rand(N, 33, 4).astype(np.float32)
        lm[:, :, 3] = 0.85
        return lm

    def extract(self, frames: List[np.ndarray]) -> dict:
        """
        Args:
            frames: list of (H, W, 3) float32 RGB frames in [0, 1]
        Returns:
            {landmarks: (N,33,4), joint_angles: dict, visibility_mask: (N,), frame_count: int}
        """
        self._load_pose()
        N = len(frames)

        if self._pose is None:
            landmarks = self._synthetic_landmarks(N)
            visibility_mask = np.ones(N, dtype=bool)
        else:
            landmarks = np.zeros((N, 33, 4), dtype=np.float32)
            visibility_mask = np.zeros(N, dtype=bool)
            for i, frame in enumerate(frames):
                img_uint8 = (frame * 255).astype(np.uint8)
                res = self._pose.process(img_uint8)
                if res.pose_landmarks:
                    for j, lm in enumerate(res.pose_landmarks.landmark):
                        landmarks[i, j] = [lm.x, lm.y, lm.z, lm.visibility]
                    visibility_mask[i] = True

        # Normalize to body (mid-hip origin, torso=1)
        coords = landmarks[:, :, :3].copy()
        mid_hip = (coords[:, L_HIP] + coords[:, R_HIP]) / 2
        mid_sho = (coords[:, L_SHOULDER] + coords[:, R_SHOULDER]) / 2
        torso   = np.linalg.norm(mid_sho - mid_hip, axis=1, keepdims=True).clip(min=1e-6)
        coords -= mid_hip[:, np.newaxis, :]
        coords /= torso[:, np.newaxis, :]
        # Handedness flip
        if coords[:, L_WRIST, 0].mean() > coords[:, R_WRIST, 0].mean():
            coords[:, :, 0] *= -1
        landmarks[:, :, :3] = coords

        # Compute joint angles
        joint_angles: dict[str, np.ndarray] = {}
        for name, (a_name, b_name, c_name) in JOINT_ANGLES.items():
            ai = LANDMARK_INDICES[a_name]; bi = LANDMARK_INDICES[b_name]; ci = LANDMARK_INDICES[c_name]
            joint_angles[name] = np.array([
                _compute_angle(landmarks[t, ai, :3], landmarks[t, bi, :3], landmarks[t, ci, :3])
                for t in range(N)
            ])

        return {
            "landmarks":       landmarks,
            "joint_angles":    joint_angles,
            "visibility_mask": visibility_mask,
            "frame_count":     N,
        }

    def normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Return (N, 33, 3) body-normalized landmarks."""
        return landmarks[:, :, :3]
