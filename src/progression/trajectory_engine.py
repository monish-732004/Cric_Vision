"""Project future learning trajectory based on current progression."""
from __future__ import annotations
import logging
from typing import List
import numpy as np

logger = logging.getLogger(__name__)


class TrajectoryEngine:
    """Extrapolates future skill scores using linear regression on recent sessions."""

    def project(
        self,
        sessions: List[dict],
        weeks_ahead: int = 12,
        sessions_per_week: float = 2.0,
    ) -> dict:
        from collections import defaultdict

        skill_scores: dict[str, list] = defaultdict(list)
        for s in sorted(sessions, key=lambda x: x.get("date", "")):
            skill_scores[s["skill"]].append(float(s["overall_score"]))

        # Mean score per session number
        session_means: list[float] = []
        by_index: dict[int, list] = defaultdict(list)
        for skill_list in skill_scores.values():
            for i, sc in enumerate(skill_list):
                by_index[i].append(sc)
        for i in sorted(by_index):
            session_means.append(float(np.mean(by_index[i])))

        if len(session_means) < 2:
            # Not enough history
            return {"session_means": session_means, "projected": [], "sessions_projected": []}

        xs = np.arange(len(session_means), dtype=float)
        slope, intercept = np.polyfit(xs, session_means, 1)

        sessions_to_project = int(weeks_ahead * sessions_per_week)
        start_x = len(session_means)
        projected = [
            float(np.clip(intercept + slope * (start_x + i), 0, 100))
            for i in range(sessions_to_project)
        ]

        sessions_to_80 = None
        for i, v in enumerate(projected):
            if v >= 80.0:
                sessions_to_80 = start_x + i
                break

        return {
            "session_means":     session_means,
            "projected":         projected,
            "sessions_projected": list(range(start_x, start_x + sessions_to_project)),
            "slope_per_session": round(float(slope), 3),
            "sessions_to_80":    sessions_to_80,
            "weeks_to_80":       round(sessions_to_80 / sessions_per_week, 1) if sessions_to_80 else None,
        }
