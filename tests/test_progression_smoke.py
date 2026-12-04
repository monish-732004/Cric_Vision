"""Smoke test for progression predictor."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.progression.feature_builder import FeatureBuilder
from src.progression.readiness_predictor import ReadinessPredictor


def test_progression_pipeline():
    np.random.seed(7)
    sessions = []
    for sess_idx in range(8):
        for skill in ["cover_drive", "defensive", "outswing", "yorker"]:
            base_score = 40 + sess_idx * 7 + np.random.randn() * 5
            sessions.append({
                "date":          f"2025-{7 + sess_idx % 3:02d}-01",
                "skill":         skill,
                "overall_score": float(np.clip(base_score, 0, 100)),
                "phase_scores": {
                    "Setup/Guard":     float(np.clip(base_score - 5, 0, 100)),
                    "Backlift/Load":   float(np.clip(base_score + 2, 0, 100)),
                    "Contact/Release": float(np.clip(base_score - 3, 0, 100)),
                    "Follow-Through":  float(np.clip(base_score + 4, 0, 100)),
                },
                "notes": "",
            })

    builder  = FeatureBuilder()
    features = builder.build(sessions)
    assert isinstance(features, dict)
    assert "total_sessions" in features
    assert features["total_sessions"] == len(sessions)  # 8 sess_idx × 4 skills = 32

    predictor = ReadinessPredictor()
    result    = predictor.predict(sessions)
    assert result["status"] in ("ok", "insufficient_data")
    if result["status"] == "ok":
        assert 0 <= result["match_readiness_score"] <= 100
        assert result["weeks_to_competitive"] >= 0

    print(f"✅ Progression smoke test passed — status: {result['status']}")
    if result["status"] == "ok":
        print(f"   Readiness: {result['match_readiness_score']:.1f}%  Band: {result['readiness_band']}")


if __name__ == "__main__":
    test_progression_pipeline()
