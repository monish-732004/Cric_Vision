"""Load rules.yaml and score a clip's metrics against one shot's checks."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from coaching import PACKAGE_DIR

RULES_PATH = PACKAGE_DIR / "rules.yaml"


@lru_cache(maxsize=4)
def load(path: str | Path = RULES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        rules = yaml.safe_load(f)
    modes = rules.get("camera_modes", {})
    defined = rules.get("metric_definitions", {})
    for shot, spec in rules["shots"].items():
        mode = spec.get("camera_mode")
        if mode not in modes:
            raise ValueError(f"rules.yaml: {shot} has camera_mode {mode!r}; expected one of {list(modes)}")
        for c in spec["checks"] + spec.get("proposed_checks", []):
            if c["metric"] not in defined:
                raise ValueError(f"rules.yaml: {shot}/{c['id']} uses {c['metric']!r}, which metric_definitions doesn't define")
        if spec.get("active", True) and not modes[mode].get("implemented"):
            raise ValueError(f"rules.yaml: {shot} is active but its camera mode {mode!r} has no metrics yet")
        for c in spec["checks"]:
            for key in ("id", "metric", "good_range", "priority", "tier", "message_fail", "message_pass", "drill"):
                if key not in c:
                    raise ValueError(f"rules.yaml: {shot}/{c.get('id', '?')} is missing '{key}'")
            if c["tier"] not in rules["tiers"]:
                raise ValueError(f"rules.yaml: {shot}/{c['id']} has unknown tier {c['tier']!r}")
        if spec.get("active", True):
            from coaching.metrics import UNITS
            unknown = [c["metric"] for c in spec["checks"] if c["metric"] not in UNITS]
            if unknown:
                raise ValueError(f"rules.yaml: {shot} is active but uses metrics that aren't implemented: {unknown}")
            unset = [c["id"] for c in spec["checks"] if c["good_range"] == [None, None]]
            if unset:
                raise ValueError(f"rules.yaml: {shot} is active but these checks have no range yet: {unset}")
    return rules


def shots() -> list[str]:
    """Shots players can choose. Inactive shots (awaiting coach approval or unimplemented metrics) are hidden."""
    return [s for s, spec in load()["shots"].items() if spec.get("active", True)]


def all_shots() -> list[str]:
    return list(load()["shots"])


def camera_mode(shot: str) -> str:
    """How this shot must be filmed: side_on | front_on (picked from the shot, never by the player)."""
    return load()["shots"][shot]["camera_mode"]


def camera_spec(mode: str | None) -> dict:
    """Name, tip, upload text and protocol for a camera mode. None (old sessions) means side-on, the only
    mode that existed before camera modes were recorded."""
    return load()["camera_modes"][mode or "side_on"]


def _miss(value: float, lo: float | None, hi: float | None) -> float:
    """How far outside the range, relative to the range width (or to the bound if one-sided)."""
    scale = (hi - lo) if lo is not None and hi is not None else abs(lo if lo is not None else hi) or 1.0
    if lo is not None and value < lo:
        return (lo - value) / scale
    if hi is not None and value > hi:
        return (value - hi) / scale
    return 0.0


def _message(c: dict, status: str, value, lo, hi) -> str:
    """Pass message, or the fail message for the side that was missed (message_low / message_high
    when the check defines them, otherwise message_fail)."""
    if status == "pass":
        return c["message_pass"]
    if status == "not_measured":
        return "Could not be measured from this clip."
    if lo is not None and value < lo:
        return c.get("message_low", c["message_fail"])
    return c.get("message_high", c["message_fail"])


def evaluate(shot: str, metrics: dict[str, float | None]) -> dict:
    """Pass/fail per check, an overall score and the corrections in priority order."""
    rules = load()
    spec = rules["shots"][shot]
    results = []
    for c in spec["checks"]:
        value = metrics.get(c["metric"])
        lo, hi = c["good_range"]
        if value is None:
            status, miss = "not_measured", None
        else:
            miss = _miss(value, lo, hi)
            status = "pass" if miss == 0 else "fail"
        results.append({
            "id": c["id"], "label": c.get("label", c["id"].replace("_", " ").capitalize()),
            "metric": c["metric"], "value": value, "good_range": [lo, hi],
            "status": status, "miss": miss, "priority": c["priority"], "tier": c["tier"],
            "message": _message(c, status, value, lo, hi),
            "drill": c["drill"] if status == "fail" else None,
            "threshold_status": c.get("threshold_status", rules.get("threshold_status")),
        })
    measured = [r for r in results if r["status"] != "not_measured"]
    passed = sum(r["status"] == "pass" for r in measured)
    corrections = sorted((r for r in results if r["status"] == "fail"), key=lambda r: (r["priority"], -r["miss"]))
    return {
        "shot": shot, "shot_name": spec["name"], "checks": results,
        "overall_score": round(100 * passed / len(measured)) if measured else None,
        "checks_measured": len(measured), "checks_passed": passed,
        "corrections": corrections,
        "threshold_status": rules.get("threshold_status"),
    }
