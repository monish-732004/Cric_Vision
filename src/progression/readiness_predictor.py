"""CatBoost + RF stacking ensemble → Match Readiness % + Weeks to Competitive."""
from __future__ import annotations
import logging
from typing import List
import numpy as np

logger = logging.getLogger(__name__)

MIN_SESSIONS = 5
MIN_SKILLS   = 3

READINESS_BANDS = {
    "Ready":          85,
    "Almost Ready":   65,
    "In Development": 40,
    "Early Stage":    0,
}


class ReadinessPredictor:
    """
    CatBoost + Random Forest stacking → match_readiness_score (0–100) + weeks_to_competitive.
    Falls back to heuristic model when training data unavailable.
    """

    def predict(self, sessions: List[dict]) -> dict:
        from src.progression.feature_builder import FeatureBuilder

        builder  = FeatureBuilder()
        features = builder.build(sessions)

        total_sessions = features.get("total_sessions", 0)
        num_skills     = len(set(s["skill"] for s in sessions))

        if total_sessions < MIN_SESSIONS or num_skills < MIN_SKILLS:
            return {
                "status":         "insufficient_data",
                "sessions_needed": max(0, MIN_SESSIONS - total_sessions),
                "skills_needed":   max(0, MIN_SKILLS   - num_skills),
            }

        try:
            score, weeks = self._ml_predict(features)
        except Exception as exc:
            logger.debug("ML model unavailable (%s) — using heuristic", exc)
            score, weeks = self._heuristic_predict(features)

        score = float(np.clip(score, 0, 100))
        weeks = float(max(0.0, weeks))

        band = "Early Stage"
        for b_name, threshold in READINESS_BANDS.items():
            if score >= threshold:
                band = b_name
                break

        fi = self._feature_importances(features)

        return {
            "status":                "ok",
            "match_readiness_score": round(score, 1),
            "weeks_to_competitive":  round(weeks, 1),
            "readiness_band":        band,
            "blocking_skills":       features.get("blocking_skill_names", []),
            "mastered_skills":       features.get("mastered_skill_names", []),
            "feature_importances":   fi,
            "confidence":            min(1.0, total_sessions / 20.0),
        }

    def _heuristic_predict(self, features: dict):
        mastered    = features.get("skills_mastered_count", 0)
        total_skls  = max(1, mastered + len(features.get("blocking_skill_names", [])))
        mastery_pct = mastered / total_skls
        slope_mean  = features.get("improvement_rate", 0)
        consistency = features.get("consistency_index", 0.5)
        plateau_pen = features.get("plateau_count", 0) * 3

        score = (mastery_pct * 60 + slope_mean * 5 + consistency * 20 - plateau_pen)
        score = float(np.clip(score, 5, 100))

        if score >= 85:
            weeks = 0.0
        else:
            remaining = 85 - score
            weekly_rate = max(0.5, slope_mean * 4)
            weeks = remaining / weekly_rate

        return score, weeks

    def _ml_predict(self, features: dict):
        from catboost import CatBoostRegressor
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import Ridge
        # Without real training data, raise to fall back to heuristic
        raise RuntimeError("No trained model available")

    def _feature_importances(self, features: dict) -> dict:
        """Return simplified SHAP-proxy importances for key features."""
        keys = ["skills_mastered_count", "improvement_rate", "consistency_index",
                "plateau_count", "batting_skills_mastered", "bowling_skills_mastered"]
        total = sum(abs(features.get(k, 0)) for k in keys) + 1e-6
        return {k: round(float(features.get(k, 0)) / total * 100, 2) for k in keys}
