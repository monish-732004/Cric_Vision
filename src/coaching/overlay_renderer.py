"""Side-by-side pose comparison overlay renderer."""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np
import cv2

logger = logging.getLogger(__name__)

COLORS = {
    "pro_skeleton":     (52, 216, 126),
    "student_skeleton": (240, 97,  74),
    "similarity_high":  (52, 216, 126),
    "similarity_low":   (240, 97,  74),
    "text":             (255, 255, 255),
    "bg_overlay":       (20,  25,  40),
}

BODY_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),
]


def _score_to_color(score: float) -> tuple:
    if score >= 0.75:
        return COLORS["similarity_high"]
    elif score >= 0.5:
        return (245, 200, 66)
    else:
        return COLORS["similarity_low"]


class OverlayRenderer:
    """Renders side-by-side pro vs student frames with pose skeletons overlaid."""

    def draw_skeleton(
        self,
        frame: np.ndarray,
        landmarks: Optional[np.ndarray],
        color: tuple,
        joint_scores: Optional[dict] = None,
    ) -> np.ndarray:
        """Draw MediaPipe skeleton on frame (uint8 BGR)."""
        if landmarks is None:
            return frame
        H, W = frame.shape[:2]
        out = frame.copy()
        # Draw connections
        for a, b in BODY_CONNECTIONS:
            if a < len(landmarks) and b < len(landmarks):
                ax = int(landmarks[a, 0] * W); ay = int(landmarks[a, 1] * H)
                bx = int(landmarks[b, 0] * W); by = int(landmarks[b, 1] * H)
                cv2.line(out, (ax, ay), (bx, by), color, 2, cv2.LINE_AA)
        # Draw joints
        for j, lm in enumerate(landmarks):
            cx = int(lm[0] * W); cy = int(lm[1] * H)
            jcolor = _score_to_color(joint_scores.get(j, 1.0)) if joint_scores else color
            cv2.circle(out, (cx, cy), 4, jcolor, -1, cv2.LINE_AA)
        return out

    def render_side_by_side(
        self,
        pro_frame: np.ndarray,
        student_frame: np.ndarray,
        pro_landmarks: Optional[np.ndarray] = None,
        student_landmarks: Optional[np.ndarray] = None,
        phase_name: str = "",
        phase_score: float = 0.0,
        overall_score: float = 0.0,
    ) -> np.ndarray:
        """Produce a 1280×480 combined frame."""
        target_h, target_w = 480, 640
        pro_rgb     = cv2.resize((pro_frame     * 255).astype(np.uint8), (target_w, target_h))
        student_rgb = cv2.resize((student_frame * 255).astype(np.uint8), (target_w, target_h))

        pro_bgr     = cv2.cvtColor(pro_rgb, cv2.COLOR_RGB2BGR)
        student_bgr = cv2.cvtColor(student_rgb, cv2.COLOR_RGB2BGR)

        if pro_landmarks is not None:
            pro_bgr     = self.draw_skeleton(pro_bgr, pro_landmarks, COLORS["pro_skeleton"])
        if student_landmarks is not None:
            student_bgr = self.draw_skeleton(student_bgr, student_landmarks, COLORS["student_skeleton"])

        # Labels
        cv2.putText(pro_bgr,     "PRO",     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["pro_skeleton"], 2)
        cv2.putText(student_bgr, "STUDENT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS["student_skeleton"], 2)

        combined = np.hstack([pro_bgr, student_bgr])

        # Score bar at bottom
        bar_h = 30
        bar   = np.zeros((bar_h, combined.shape[1], 3), dtype=np.uint8)
        fill  = int(combined.shape[1] * overall_score / 100)
        bar[:, :fill] = COLORS["similarity_high"]
        label = f"{phase_name}  |  Phase: {phase_score:.0f}%  |  Overall: {overall_score:.0f}%"
        cv2.putText(bar, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["text"], 1)

        return np.vstack([combined, bar])

    def export_comparison_video(
        self,
        pro_frames: list,
        student_frames: list,
        dtw_path: list,
        pro_landmarks_seq: Optional[list] = None,
        student_landmarks_seq: Optional[list] = None,
        phase_names: Optional[list] = None,
        phase_scores: Optional[dict] = None,
        overall_score: float = 0.0,
        output_path: str = "output_comparison.mp4",
        fps: int = 15,
    ) -> str:
        H, W = 510, 1280
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

        for i, (pi, si) in enumerate(dtw_path):
            pf = pro_frames[pi]     if pi < len(pro_frames)     else pro_frames[-1]
            sf = student_frames[si] if si < len(student_frames) else student_frames[-1]
            pl = pro_landmarks_seq[pi]     if pro_landmarks_seq     and pi < len(pro_landmarks_seq)     else None
            sl = student_landmarks_seq[si] if student_landmarks_seq and si < len(student_landmarks_seq) else None
            phase = (phase_names[min(i, len(phase_names)-1)] if phase_names else "")
            ps    = phase_scores.get(phase, 0.0) if phase_scores else 0.0

            frame_out = self.render_side_by_side(pf, sf, pl, sl, phase, ps, overall_score)
            if frame_out.shape[:2] != (H, W):
                frame_out = cv2.resize(frame_out, (W, H))
            writer.write(cv2.cvtColor(frame_out, cv2.COLOR_RGB2BGR) if frame_out.shape[2] == 3 else frame_out)

        writer.release()
        logger.info("Saved comparison video to %s", output_path)
        return output_path
