"""Smoke test for coaching pipeline — no real video or models needed."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.coaching.sequence_aligner import SequenceAligner
from src.coaching.similarity_engine import SimilarityEngine
from src.coaching.recommendation_engine import RecommendationEngine


def test_full_coaching_pipeline():
    N = 30
    np.random.seed(42)

    pro_angles = {
        "right_elbow_angle": np.linspace(160, 80, N) + np.random.randn(N)*3,
        "left_elbow_angle":  np.linspace(170, 90, N) + np.random.randn(N)*3,
        "right_knee_angle":  np.linspace(170, 130, N) + np.random.randn(N)*3,
        "left_knee_angle":   np.linspace(168, 135, N) + np.random.randn(N)*3,
        "right_hip_angle":   np.linspace(175, 140, N) + np.random.randn(N)*3,
        "left_hip_angle":    np.linspace(172, 145, N) + np.random.randn(N)*3,
        "shoulder_angle":    np.linspace(20,   45, N) + np.random.randn(N)*3,
        "trunk_lean_angle":  np.linspace(85,   60, N) + np.random.randn(N)*3,
    }
    student_angles = {k: v + np.random.randn(N)*15 for k, v in pro_angles.items()}

    aligner    = SequenceAligner()
    alignment  = aligner.align(pro_angles, student_angles)
    pro_phases = aligner.segment_phases(pro_angles, "batting")
    stu_phases = aligner.segment_phases(student_angles, "batting")

    assert "path"         in alignment
    assert "dtw_distance" in alignment

    engine     = SimilarityEngine()
    similarity = engine.compute_similarity(
        pro_angles, student_angles, alignment["path"], pro_phases, stu_phases, "batting"
    )
    assert 0 <= similarity["overall_score"] <= 100, f"Score out of range: {similarity['overall_score']}"
    assert len(similarity["phase_scores"]) == 4, f"Expected 4 phases, got {len(similarity['phase_scores'])}"

    rec_engine = RecommendationEngine()
    recs = rec_engine.generate(
        similarity, "batting", "Virat Kohli",
        {k: float(v.mean()) for k, v in pro_angles.items()},
        {k: float(v.mean()) for k, v in student_angles.items()},
        {}, {},
    )
    assert "adopt" in recs
    assert "good"  in recs
    assert "skip"  in recs

    print(f"✅ Coaching smoke test passed — overall: {similarity['overall_score']:.1f}%")
    print(f"   Adopt: {len(recs['adopt'])}  Good: {len(recs['good'])}  Skip: {len(recs['skip'])}")


if __name__ == "__main__":
    test_full_coaching_pipeline()
