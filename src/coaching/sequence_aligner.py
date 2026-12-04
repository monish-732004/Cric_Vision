"""DTW sequence alignment and phase segmentation for coaching."""
from __future__ import annotations
import logging
import sys
import os
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

# Bowl Release ResNet lives inside the dataset package
_BOWL_PKG = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/cricket-bowl-release-challenge-main/cricket-bowl-release-challenge-main")
)

BATTING_PHASE_NAMES  = ["Setup/Guard", "Backlift", "Downswing + Contact", "Follow-Through"]
BOWLING_PHASE_NAMES  = ["Run-Up", "Load/Coil", "Release", "Follow-Through"]


class SequenceAligner:
    """DTW-based alignment between pro and student sequences."""

    def align(self, pro_angles: dict, student_angles: dict) -> dict:
        """
        Align two joint-angle sequences using FastDTW (cosine distance).
        Falls back to Euclidean distance if scipy unavailable.
        """
        angle_keys = list(pro_angles.keys())
        pro_seq = np.column_stack([pro_angles[k] for k in angle_keys])        # (N_pro, 8)
        stu_seq = np.column_stack([student_angles[k] for k in angle_keys])    # (N_stu, 8)

        try:
            from fastdtw import fastdtw
            from scipy.spatial.distance import cosine
            distance, path = fastdtw(pro_seq, stu_seq, dist=cosine)
        except Exception:
            # Fallback: simple L2 alignment
            distance = float(np.mean(np.abs(pro_seq[:min(len(pro_seq), len(stu_seq))] -
                                            stu_seq[:min(len(pro_seq), len(stu_seq))])))
            n = min(len(pro_seq), len(stu_seq))
            path = list(zip(range(n), range(n)))

        pro_idx = [p[0] for p in path]
        stu_idx = [p[1] for p in path]
        alignment_ratio = len(set(pro_idx)) / max(len(pro_seq), 1)

        return {
            "path":            path,
            "dtw_distance":    float(distance),
            "pro_indices":     pro_idx,
            "student_indices": stu_idx,
            "alignment_ratio": alignment_ratio,
        }

    def segment_phases(self, joint_angles: dict, action_type: str = "batting") -> dict:
        """
        Divide the sequence into 4 action phases.
        Uses local extrema on the dominant angle; falls back to equal quarters.
        """
        key_angle = "right_elbow_angle" if action_type == "batting" else "trunk_lean_angle"
        signal = joint_angles.get(key_angle, list(joint_angles.values())[0])
        N = len(signal)
        phase_names = BATTING_PHASE_NAMES if action_type == "batting" else BOWLING_PHASE_NAMES

        if N < 60:
            # Equal quarter fallback
            q = N // 4
            boundaries = [0, q, 2*q, 3*q, N]
        else:
            try:
                from scipy.ndimage import gaussian_filter1d
                from scipy.signal import argrelextrema
                smooth = gaussian_filter1d(signal, sigma=2)
                maxima = argrelextrema(smooth, np.greater, order=5)[0]
                minima = argrelextrema(smooth, np.less, order=5)[0]
                pivots = sorted(np.concatenate([[0], maxima, minima, [N - 1]]))
                # Keep only 3 pivots (separating 4 phases)
                if len(pivots) >= 5:
                    step = len(pivots) // 4
                    pivots = [pivots[0], pivots[step], pivots[2*step], pivots[3*step], pivots[-1]]
                elif len(pivots) < 5:
                    q = N // 4
                    pivots = [0, q, 2*q, 3*q, N]
                boundaries = [int(p) for p in pivots[:5]]
            except Exception:
                q = N // 4
                boundaries = [0, q, 2*q, 3*q, N]

        phases = {}
        for i, name in enumerate(phase_names):
            phases[name] = (boundaries[i], boundaries[i + 1])

        return phases

    def find_release_frame(self, frames: list, weights_path: Optional[str] = None) -> Optional[int]:
        """
        Use the Bowl Release Challenge ResNet as a binary frame scorer to find the
        frame with peak release probability.

        Args:
            frames: list of (H, W, 3) float32 RGB frames in [0, 1]
            weights_path: optional path to model_best.pth from the Bowl Release training run.
                          If None, tries the default location inside the dataset folder.

        Returns:
            Index of the peak-release frame, or None if the model cannot be loaded.
        """
        if not frames:
            return None

        # Locate weights
        if weights_path is None:
            candidates = [
                os.path.join(_BOWL_PKG, "model_best.pth"),
                os.path.join(_BOWL_PKG, "model_final.pth"),
                os.path.join("data", "bowl_release_weights.pth"),
            ]
            weights_path = next((p for p in candidates if os.path.exists(p)), None)

        try:
            import torch
            from torchvision import transforms

            # Import the Bowl Release model from its own package
            if _BOWL_PKG not in sys.path:
                sys.path.insert(0, _BOWL_PKG)
            from bowlrelease.model import resnet as br_resnet  # type: ignore

            model = br_resnet.CricketBaseModel()
            if weights_path and os.path.exists(weights_path):
                state = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state)
                logger.info("Bowl Release ResNet loaded from %s", weights_path)
            else:
                logger.warning(
                    "Bowl Release weights not found — using ImageNet init for release detection"
                )
            model.eval()

            tf = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

            probs = []
            with torch.no_grad():
                for frame in frames:
                    img = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
                    t = tf(img).unsqueeze(0)           # (1, C, H, W)
                    logits = model(t)                  # (1, 2)
                    p = torch.softmax(logits, dim=1)[0, 1].item()  # P(is_release)
                    probs.append(p)

            peak = int(np.argmax(probs))
            logger.info("Release frame detected at index %d (p=%.3f)", peak, probs[peak])
            return peak

        except Exception as exc:
            logger.warning("find_release_frame failed: %s", exc)
            return None
