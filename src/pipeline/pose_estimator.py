"""MediaPipe pose estimation and biomechanical feature extraction."""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

_VISIBILITY_THRESHOLD = 0.5


def _landmark_xy(lm: dict, name: str) -> Optional[tuple[float, float]]:
    entry = lm.get(name)
    if entry is None or entry[3] < _VISIBILITY_THRESHOLD:
        return None
    return entry[0], entry[1]


def _dist(a: Optional[tuple], b: Optional[tuple]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(a: Optional[tuple], b: Optional[tuple], c: Optional[tuple]) -> Optional[float]:
    """Angle at vertex *b* formed by a-b-c in degrees."""
    if a is None or b is None or c is None:
        return None
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag = math.hypot(*v1) * math.hypot(*v2)
    if mag < 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / mag))))


class PoseEstimator:
    """Runs MediaPipe Pose on frames and extracts biomechanical features."""

    def __init__(self) -> None:
        self._mp_pose = None
        self._pose = None
        self._try_init()

    def _try_init(self) -> None:
        try:
            import mediapipe as mp  # type: ignore

            self._mp_pose = mp.solutions.pose
            self._pose = self._mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe Pose initialised.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("MediaPipe not available (%s) — stub mode active.", exc)

    def estimate_frame(self, frame: np.ndarray) -> dict[str, tuple[float, float, float, float]]:
        """Run pose estimation on a single BGR frame.

        Returns:
            {landmark_name: (x, y, z, visibility)} normalised [0,1] for x,y.
        """
        if self._pose is None:
            return self._stub_landmarks()

        import mediapipe as mp

        rgb = frame[..., ::-1].copy()
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return {}

        lm_names = [lm.name.lower() for lm in self._mp_pose.PoseLandmark]
        out = {}
        for name, lm in zip(lm_names, result.pose_landmarks.landmark):
            out[name] = (lm.x, lm.y, lm.z, lm.visibility)
        return out

    def _stub_landmarks(self) -> dict[str, tuple[float, float, float, float]]:
        """Return plausible fake landmarks for testing without MediaPipe."""
        rng = np.random.default_rng(0)
        names = [
            "nose", "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow", "left_wrist", "right_wrist",
            "left_hip", "right_hip",
            "left_knee", "right_knee",
            "left_ankle", "right_ankle",
            "left_heel", "right_heel",
        ]
        out = {}
        for n in names:
            x, y = rng.uniform(0.2, 0.8, 2)
            out[n] = (float(x), float(y), 0.0, 0.9)
        return out

    def extract_features_from_clip(
        self,
        frames: list[np.ndarray],
        role: str = "batter",
    ) -> dict[str, Optional[float]]:
        """Extract biomechanical features from a sequence of frames for a player.

        Args:
            frames: List of BGR frames for the clip.
            role: 'batter' or 'bowler'.

        Returns:
            Feature dict; None values indicate unreliable estimates.
        """
        landmarks_seq = [self.estimate_frame(f) for f in frames]
        good = [lm for lm in landmarks_seq if lm]
        quality = len(good) / max(len(landmarks_seq), 1)
        logger.debug("Pose quality %.2f (%d/%d frames)", quality, len(good), len(landmarks_seq))

        if role == "batter":
            return self._batting_features(landmarks_seq)
        return self._bowling_features(landmarks_seq)

    def _batting_features(
        self, landmarks_seq: list[dict]
    ) -> dict[str, Optional[float]]:
        lm_list = [lm for lm in landmarks_seq if lm]
        if not lm_list:
            return {k: None for k in [
                "foot_spread", "body_rotation", "bat_elbow_angle",
                "weight_transfer_direction", "head_stability",
            ]}

        # foot_spread at impact frame (middle of sequence)
        mid = lm_list[len(lm_list) // 2]
        la = _landmark_xy(mid, "left_ankle")
        ra = _landmark_xy(mid, "right_ankle")
        foot_spread = _dist(la, ra)

        # body_rotation: mean shoulder-line angle across frames
        rotations = []
        for lm in lm_list:
            ls = _landmark_xy(lm, "left_shoulder")
            rs = _landmark_xy(lm, "right_shoulder")
            if ls and rs:
                rotations.append(math.degrees(math.atan2(rs[1] - ls[1], rs[0] - ls[0])))
        body_rotation = float(np.mean(rotations)) if rotations else None

        # bat_elbow_angle: right elbow angle at mid-frame
        rs = _landmark_xy(mid, "right_shoulder")
        re = _landmark_xy(mid, "right_elbow")
        rw = _landmark_xy(mid, "right_wrist")
        bat_elbow_angle = _angle(rs, re, rw)

        # weight_transfer: lateral movement of hip CoM
        hip_xs = []
        for lm in lm_list:
            lh = _landmark_xy(lm, "left_hip")
            rh = _landmark_xy(lm, "right_hip")
            if lh and rh:
                hip_xs.append((lh[0] + rh[0]) / 2)
        if len(hip_xs) >= 2:
            weight_transfer_direction = float(np.sign(hip_xs[-1] - hip_xs[0]))
        else:
            weight_transfer_direction = None

        # head_stability: variance of nose x position
        nose_xs = []
        for lm in lm_list:
            n = _landmark_xy(lm, "nose")
            if n:
                nose_xs.append(n[0])
        head_stability = float(np.var(nose_xs)) if len(nose_xs) >= 2 else None

        return {
            "foot_spread": foot_spread,
            "body_rotation": body_rotation,
            "bat_elbow_angle": bat_elbow_angle,
            "weight_transfer_direction": weight_transfer_direction,
            "head_stability": head_stability,
        }

    def _bowling_features(
        self, landmarks_seq: list[dict]
    ) -> dict[str, Optional[float]]:
        lm_list = [lm for lm in landmarks_seq if lm]
        if not lm_list:
            return {k: None for k in [
                "stride_length", "arm_angle_at_release",
                "wrist_speed_estimate", "follow_through_length",
            ]}

        # stride_length at delivery (mid-frame)
        mid = lm_list[len(lm_list) // 2]
        la = _landmark_xy(mid, "left_ankle")
        ra = _landmark_xy(mid, "right_ankle")
        stride_length = _dist(la, ra)

        # arm_angle_at_release
        rs = _landmark_xy(mid, "right_shoulder")
        re = _landmark_xy(mid, "right_elbow")
        rw = _landmark_xy(mid, "right_wrist")
        arm_angle_at_release = _angle(rs, re, rw)

        # wrist_speed: displacement of wrist over last 5 frames before release
        release_idx = max(0, len(lm_list) // 2)
        pre_release = lm_list[max(0, release_idx - 5): release_idx + 1]
        wrist_positions = [_landmark_xy(lm, "right_wrist") for lm in pre_release]
        wrist_positions = [p for p in wrist_positions if p is not None]
        if len(wrist_positions) >= 2:
            wrist_speed_estimate = _dist(wrist_positions[0], wrist_positions[-1])
        else:
            wrist_speed_estimate = None

        # follow_through: wrist displacement after release
        post_release = lm_list[release_idx:]
        post_wrists = [_landmark_xy(lm, "right_wrist") for lm in post_release]
        post_wrists = [p for p in post_wrists if p is not None]
        if len(post_wrists) >= 2:
            follow_through_length = _dist(post_wrists[0], post_wrists[-1])
        else:
            follow_through_length = None

        return {
            "stride_length": stride_length,
            "arm_angle_at_release": arm_angle_at_release,
            "wrist_speed_estimate": wrist_speed_estimate,
            "follow_through_length": follow_through_length,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pe = PoseEstimator()
    dummy_frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(15)]
    batting = pe.extract_features_from_clip(dummy_frames, role="batter")
    bowling = pe.extract_features_from_clip(dummy_frames, role="bowler")
    print("Batting features:", batting)
    print("Bowling features:", bowling)
