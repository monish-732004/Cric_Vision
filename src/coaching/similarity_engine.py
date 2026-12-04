"""Compute similarity scores between pro and student joint-angle sequences."""
from __future__ import annotations
import logging
import numpy as np

logger = logging.getLogger(__name__)

JOINT_GROUPS = {
    "arms_elbow": ["right_elbow_angle", "left_elbow_angle"],
    "legs_knee":  ["right_knee_angle",  "left_knee_angle"],
    "hips":       ["right_hip_angle",   "left_hip_angle"],
    "shoulders":  ["shoulder_angle"],
    "trunk":      ["trunk_lean_angle"],
}

BATTING_PHASE_FOCUS = {
    "Setup/Guard":         ["legs_knee", "trunk"],
    "Backlift":            ["arms_elbow", "shoulders"],
    "Downswing + Contact": ["arms_elbow", "hips", "trunk"],
    "Follow-Through":      ["arms_elbow", "shoulders", "trunk"],
}

BOWLING_PHASE_FOCUS = {
    "Run-Up":         ["legs_knee"],
    "Load/Coil":      ["hips", "trunk"],
    "Release":        ["arms_elbow", "shoulders"],
    "Follow-Through": ["trunk", "legs_knee"],
}

PHASE_WEIGHTS_BATTING  = {"Setup/Guard": 0.5, "Backlift": 1.0, "Downswing + Contact": 2.0, "Follow-Through": 1.0}
PHASE_WEIGHTS_BOWLING  = {"Run-Up": 0.5, "Load/Coil": 1.5, "Release": 2.0, "Follow-Through": 1.0}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SimilarityEngine:
    """Per-phase, per-joint-group similarity scoring."""

    def compute_similarity(
        self,
        pro_angles: dict,
        student_angles: dict,
        dtw_path: list,
        pro_phases: dict,
        student_phases: dict,
        action_type: str = "batting",
    ) -> dict:
        phase_focus   = BATTING_PHASE_FOCUS if action_type == "batting" else BOWLING_PHASE_FOCUS
        phase_weights = PHASE_WEIGHTS_BATTING if action_type == "batting" else PHASE_WEIGHTS_BOWLING

        # Align sequences via DTW path
        pro_idx = [p[0] for p in dtw_path]
        stu_idx = [p[1] for p in dtw_path]
        aligned_pro = {k: np.array([pro_angles[k][i] for i in pro_idx if i < len(pro_angles[k])]) for k in pro_angles}
        aligned_stu = {k: np.array([student_angles[k][i] for i in stu_idx if i < len(student_angles[k])]) for k in student_angles}

        # Per-joint-group scores
        jg_scores: dict[str, float] = {}
        for group, angle_keys in JOINT_GROUPS.items():
            sims = []
            for ak in angle_keys:
                if ak in aligned_pro and ak in aligned_stu:
                    sims.append(_cosine_sim(aligned_pro[ak], aligned_stu[ak]))
            jg_scores[group] = float(np.mean(sims) * 100) if sims else 50.0

        # Per-phase scores
        phase_scores: dict[str, float] = {}
        for phase_name, focus_groups in phase_focus.items():
            vals = [jg_scores[g] for g in focus_groups if g in jg_scores]
            phase_scores[phase_name] = float(np.mean(vals)) if vals else 50.0

        # Weighted overall score
        total_w = sum(phase_weights.values())
        overall = sum(phase_scores.get(p, 50.0) * w for p, w in phase_weights.items()) / total_w

        # Frame-level similarity curve
        all_pro = np.column_stack([aligned_pro[k] for k in pro_angles if k in aligned_pro])
        all_stu = np.column_stack([aligned_stu[k] for k in student_angles if k in aligned_stu])
        n = min(len(all_pro), len(all_stu))
        frame_sim = np.array([
            _cosine_sim(all_pro[i], all_stu[i]) * 100
            for i in range(n)
        ])

        worst_phase = min(phase_scores, key=phase_scores.get)
        best_phase  = max(phase_scores, key=phase_scores.get)

        return {
            "overall_score":       float(np.clip(overall, 0, 100)),
            "phase_scores":        {k: round(v, 1) for k, v in phase_scores.items()},
            "joint_group_scores":  {k: round(v, 1) for k, v in jg_scores.items()},
            "frame_similarity_curve": frame_sim.tolist(),
            "worst_phase":         worst_phase,
            "best_phase":          best_phase,
        }
