"""Build feature vector for ReadinessPredictor from raw session list."""
from __future__ import annotations
import logging
from collections import defaultdict
from typing import List
import numpy as np

logger = logging.getLogger(__name__)

MASTERY_THRESHOLD = 80.0
MASTERY_SESSIONS  = 3
GOOD_THRESHOLD    = 60.0


class FeatureBuilder:
    """Converts a list of coaching sessions into a flat feature dict for CatBoost/RF."""

    def build(self, sessions: List[dict]) -> dict:
        skill_sessions: dict[str, list] = defaultdict(list)
        for s in sorted(sessions, key=lambda x: x.get("date", "")):
            skill_sessions[s["skill"]].append(s)

        features: dict = {}
        mastered_skills:  list[str] = []
        blocking_skills:  list[str] = []
        score_slopes:     list[float] = []
        improvement_rates: list[float] = []
        plateau_count = 0
        total_sessions = len(sessions)
        features["total_sessions"] = total_sessions

        for skill, sess_list in skill_sessions.items():
            scores = [s["overall_score"] for s in sess_list]
            n      = len(scores)

            # Mastery
            last3    = scores[-MASTERY_SESSIONS:]
            mastered = n >= MASTERY_SESSIONS and all(s >= MASTERY_THRESHOLD for s in last3)
            features[f"is_mastered_{skill}"]         = int(mastered)
            features[f"mastery_score_{skill}"]       = float(scores[-1]) if scores else 0.0
            features[f"sessions_to_master_{skill}"]  = n

            if mastered:
                mastered_skills.append(skill)
            elif scores and scores[-1] < GOOD_THRESHOLD:
                blocking_skills.append(skill)

            # Velocity (slope over last 5)
            last5 = scores[-5:]
            if len(last5) >= 2:
                xs    = np.arange(len(last5), dtype=float)
                slope = float(np.polyfit(xs, last5, 1)[0])
            else:
                slope = 0.0
            features[f"score_slope_{skill}"] = slope
            score_slopes.append(slope)

            # Improvement rate
            if len(scores) >= 2:
                improvement_rates.append(float(scores[-1] - scores[0]) / (n - 1))

            # Plateau detection
            if slope < 1.0 and n >= 3:
                plateau_count += 1

            # Consistency
            features[f"score_variance_{skill}"] = float(np.std(scores)) if len(scores) > 1 else 0.0

            # Phase 3 (Contact/Release)
            p3_scores = [s["phase_scores"].get("Contact/Release", s["overall_score"]) for s in sess_list]
            features[f"phase3_score_{skill}"] = float(p3_scores[-1]) if p3_scores else 0.0
            if len(p3_scores) >= 2:
                xs_p3 = np.arange(len(p3_scores[-5:]), dtype=float)
                features[f"phase3_trend_{skill}"] = float(np.polyfit(xs_p3, p3_scores[-5:], 1)[0])
            else:
                features[f"phase3_trend_{skill}"] = 0.0

        features["improvement_rate"]      = float(np.mean(improvement_rates)) if improvement_rates else 0.0
        features["plateau_count"]         = plateau_count
        features["skills_mastered_count"] = len(mastered_skills)

        batting_skills  = [s for s in mastered_skills if s in ["cover_drive","defensive","flick","hook","late_cut","lofted","pull","square_cut","straight_drive","sweep"]]
        bowling_skills  = [s for s in mastered_skills if s in ["outswing","inswing","off_spin","leg_spin","yorker","bouncer","slower_ball","seam_straight"]]
        features["batting_skills_mastered"] = len(batting_skills)
        features["bowling_skills_mastered"] = len(bowling_skills)
        features["mastered_skill_names"]  = mastered_skills
        features["blocking_skill_names"]  = blocking_skills

        # Consistency index
        all_vars = [features.get(f"score_variance_{sk}", 0.0) for sk in skill_sessions]
        features["consistency_index"] = float(np.mean([1.0 / (v + 1) for v in all_vars])) if all_vars else 0.0

        return features
