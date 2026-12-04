"""Generate coaching recommendations from similarity analysis."""
from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger(__name__)

COACHING_TEMPLATES: dict[tuple, dict] = {
    ("batting", "Backlift", "arms_elbow"): {
        "adopt": "Your backlift elbow is too low (avg {student_angle:.0f}° vs pro's {pro_angle:.0f}°). Raise the elbow higher — creates straight bat path on downswing. Drill: shadow-bat in front of mirror, pause at peak backlift and check elbow height.",
        "good":  "Backlift elbow matches {pro_name}'s ({student_angle:.0f}° vs {pro_angle:.0f}°). Keep this.",
        "skip":  "{pro_name}'s looping backlift relies on exceptional wrist strength. Compact backlift is more reliable.",
    },
    ("batting", "Downswing + Contact", "arms_elbow"): {
        "adopt": "At contact your elbow is {student_angle:.0f}° (bent) vs {pro_angle:.0f}°. Lead with elbow down, keep wrists behind the bat. Drill: tee drills.",
        "good":  "Elbow at contact is solid ({student_angle:.0f}° vs {pro_angle:.0f}°). Good timing foundation.",
        "skip":  "{pro_name} hyper-extends at contact due to long arms. Can cause elbow strain for your build.",
    },
    ("batting", "Downswing + Contact", "legs_knee"): {
        "adopt": "Front knee {student_angle:.0f}° at contact vs {pro_name}'s {pro_angle:.0f}°. Drive front foot further down pitch. Drill: cone foot-position drill.",
        "good":  "Front knee drive matches {pro_name}'s. Good reach and power.",
        "skip":  "This knee drive requires significant hip flexibility — prioritise mobility work first.",
    },
    ("batting", "Follow-Through", "trunk"): {
        "adopt": "Follow-through trunk lean {student_angle:.0f}° vs {pro_angle:.0f}°. Let bat finish high over the shoulder — a full follow-through transfers momentum.",
        "good":  "Follow-through lean matches {pro_name}'s. You're completing the shot fully.",
        "skip":  None,
    },
    ("batting", "Setup/Guard", "trunk"): {
        "adopt": "Stance trunk ({student_angle:.0f}°) too upright vs {pro_name}'s ({pro_angle:.0f}°). Lean slightly forward at hips — keeps weight over front foot.",
        "good":  "Stance is well-balanced. Matches {pro_name}'s guard position.",
        "skip":  None,
    },
    ("bowling", "Load/Coil", "hips"): {
        "adopt": "Hip-shoulder separation at load {student_angle:.0f}° vs {pro_name}'s {pro_angle:.0f}°. Coil hips toward off side before rotating. Drill: side-throw wall drills.",
        "good":  "Hip coil at load matches {pro_name}'s. Good separation.",
        "skip":  None,
    },
    ("bowling", "Release", "arms_elbow"): {
        "adopt": "Elbow at release {student_angle:.0f}° (flexed) vs {pro_name}'s {pro_angle:.0f}°. Straighter arm through the crease = more pace. Drill: wall-touch bowling.",
        "good":  "Arm action at release matches {pro_name}'s. Keep your action clean.",
        "skip":  "{pro_name}'s hyper-extended release requires extreme shoulder rotation — build rotator cuff strength first.",
    },
    ("bowling", "Follow-Through", "trunk"): {
        "adopt": "Trunk lean in follow-through {student_angle:.0f}° vs {pro_angle:.0f}°. Bow toward the batsman after delivery — reduces injury risk. Drill: exaggerate bowing.",
        "good":  "Follow-through trunk angle matches {pro_name}'s. Bowling safely.",
        "skip":  None,
    },
}

ADOPT_THRESHOLD = 60
GOOD_THRESHOLD  = 80
BODY_DIFF_SKIP  = 0.15


class RecommendationEngine:

    def generate(
        self,
        similarity_result: dict,
        action_type: str,
        pro_name: str,
        pro_angles_mean: dict,
        student_angles_mean: dict,
        pro_body_ratios: dict,
        student_body_ratios: dict,
        delivery_type: "str | None" = None,
    ) -> dict:
        # delivery_type is informational only — recommendations are derived
        # entirely from pose similarity scores, so None is fully supported.
        phase_scores = similarity_result.get("phase_scores", {})
        jg_scores    = similarity_result.get("joint_group_scores", {})

        adopt: list[dict] = []
        good:  list[dict] = []
        skip:  list[dict] = []

        for (a_type, phase, jg), templates in COACHING_TEMPLATES.items():
            if a_type != action_type:
                continue
            score = jg_scores.get(jg, 50.0)
            phase_score = phase_scores.get(phase, 50.0)

            # Representative angles
            angle_key = f"right_{jg.split('_')[0]}_angle" if "right" in "_".join(COACHING_TEMPLATES[(a_type, phase, jg)].get("adopt", "")) else f"{jg}_angle"
            # best-effort angle lookup
            pro_angle  = _lookup_angle(pro_angles_mean, jg)
            stu_angle  = _lookup_angle(student_angles_mean, jg)

            fmt = {"pro_name": pro_name, "pro_angle": pro_angle, "student_angle": stu_angle}

            if score < ADOPT_THRESHOLD:
                # Check body-ratio skip condition
                body_skip = _check_body_skip(pro_body_ratios, student_body_ratios, jg, BODY_DIFF_SKIP)
                skip_msg  = templates.get("skip")
                if body_skip and skip_msg:
                    try:
                        skip.append({"phase": phase, "joint_group": jg, "score": score,
                                     "message": skip_msg.format(**fmt)})
                    except Exception:
                        skip.append({"phase": phase, "joint_group": jg, "score": score, "message": skip_msg})
                else:
                    adopt_msg = templates.get("adopt", "")
                    try:
                        adopt_msg = adopt_msg.format(**fmt)
                    except Exception:
                        pass
                    drill = _extract_drill(adopt_msg)
                    adopt.append({"phase": phase, "joint_group": jg, "score": score,
                                  "headline": f"Improve {jg.replace('_', ' ')} in {phase}",
                                  "detail":   adopt_msg,
                                  "drill":    drill,
                                  "priority": int(ADOPT_THRESHOLD - score)})
            elif score >= GOOD_THRESHOLD:
                good_msg = templates.get("good", "")
                try:
                    good_msg = good_msg.format(**fmt)
                except Exception:
                    pass
                good.append({"phase": phase, "joint_group": jg, "score": score, "message": good_msg})

        adopt.sort(key=lambda x: -x["priority"])
        top_priority_drill = adopt[0]["drill"] if adopt else "Continue current training plan."

        worst = similarity_result.get("worst_phase", "")
        overall_score = similarity_result.get("overall_score", 50.0)
        if overall_score >= 80:
            verdict = "Excellent technique — minor refinements only"
        elif overall_score >= 65:
            verdict = "Good foundation — focus on the highlighted areas"
        elif overall_score >= 50:
            verdict = "Developing technique — consistent drill work needed"
        else:
            verdict = "Significant gaps — prioritise fundamentals"

        return {
            "adopt": adopt, "good": good, "skip": skip,
            "overall_verdict":    verdict,
            "top_priority_drill": top_priority_drill,
            "delivery_type":      delivery_type,   # None when weights not loaded
        }


def _lookup_angle(angles_mean: dict, jg: str) -> float:
    for k, v in angles_mean.items():
        if jg.split("_")[0] in k:
            return round(float(v), 1)
    return 90.0


def _check_body_skip(pro_ratios: dict, stu_ratios: dict, jg: str, threshold: float) -> bool:
    key = jg
    if key in pro_ratios and key in stu_ratios:
        return abs(pro_ratios[key] - stu_ratios[key]) > threshold
    return False


def _extract_drill(text: str) -> str:
    if "Drill:" in text:
        return text.split("Drill:")[-1].strip()
    if "drill" in text.lower():
        sentences = text.split(".")
        for s in sentences:
            if "drill" in s.lower():
                return s.strip() + "."
    return text[:80] + "..." if len(text) > 80 else text
