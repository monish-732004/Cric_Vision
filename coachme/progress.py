"""Sidebar progress for CoachMe: day / week / month stats with change arrows and small trend charts.

Shots are combined, and checks that two shots share (e.g. head over front knee) are pooled, but only
clips against ONE delivery type are ever compared (technique changes between a bowler, a bowling
machine, throwdowns and sidearm; Peploe, King & Harland 2014). The default is the delivery type of the
most recent clip. Practice days and the streak count every clip, whatever the delivery.
Clips the guard rejected count as practice days but never in scores or pass rates.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta

from coaching import rules as rules_mod
from coaching.metrics import UNITS
from coaching.tracking import DELIVERIES, Tracker, _spark, delivery_name, iso_week

UNRECORDED = "unrecorded"     # API name for sessions from before delivery type was recorded

TREND_LEN = {"day": 7, "week": 6, "month": 6}


def period_key(d: date, period: str) -> str:
    if period == "day":
        return d.isoformat()
    if period == "week":
        return iso_week(d)
    return f"{d.year}-{d.month:02d}"


def period_keys(today: date, period: str, n: int) -> list[str]:
    """The last n period keys, oldest first, ending with the current period."""
    keys, d = [], today
    while len(keys) < n:
        k = period_key(d, period)
        if k not in keys:
            keys.append(k)
        d -= timedelta(days=1)
    return keys[::-1]


def short_label(key: str, period: str) -> str:
    if period == "day":
        return date.fromisoformat(key).strftime("%a")
    if period == "week":
        return key[-3:]
    return date(int(key[:4]), int(key[5:]), 1).strftime("%b")


def arrow(delta: float | None, eps: float) -> str:
    if delta is None:
        return "–"
    return "↑" if delta > eps else "↓" if delta < -eps else "→"


def labels() -> dict[str, str]:
    out = {}
    shots = rules_mod.load()["shots"]
    for s in rules_mod.shots():
        for c in shots[s]["checks"]:
            out[c["id"]] = c["label"]
    return out


def shared_range(metric: str):
    shots = rules_mod.load()["shots"]
    ranges = {tuple(c["good_range"]) for s in rules_mod.shots() for c in shots[s]["checks"] if c["metric"] == metric}
    return list(next(iter(ranges))) if len(ranges) == 1 else None


def progress(tracker: Tracker, user_name: str, period: str, today: date | None = None,
             delivery: str | None = None) -> dict:
    """`delivery`: a DELIVERIES key or UNRECORDED; None = the delivery type of the most recent clip."""
    today = today or date.today()
    u = tracker.user(user_name)
    tiers = rules_mod.load()["tiers"]
    if not tiers[u["tier"]]["progress"]:
        week = iso_week(today)
        return {"locked": True, "used": tracker.clips_this_week(u["id"], week),
                "limit": tiers[u["tier"]]["max_clips_per_week"]}

    with closing(sqlite3.connect(tracker.path)) as c:
        c.row_factory = sqlite3.Row
        all_clips = c.execute("SELECT id, date, analysable, overall_score, delivery FROM clips WHERE user_id = ? "
                              "ORDER BY date, id", (u["id"],)).fetchall()
        metrics = c.execute("SELECT m.clip_id, m.metric, m.value FROM metrics m JOIN clips k ON k.id = m.clip_id "
                            "WHERE k.user_id = ? AND k.analysable = 1", (u["id"],)).fetchall()
        checks = c.execute("SELECT r.clip_id, r.check_id, r.status FROM check_results r JOIN clips k ON k.id = r.clip_id "
                           "WHERE k.user_id = ? AND k.analysable = 1", (u["id"],)).fetchall()

    present = list(dict.fromkeys(r["delivery"] or UNRECORDED for r in all_clips))
    if delivery is None:
        delivery = (all_clips[-1]["delivery"] or UNRECORDED) if all_clips else None
    clips = [r for r in all_clips if (r["delivery"] or UNRECORDED) == delivery]

    key_of = {r["id"]: period_key(date.fromisoformat(r["date"]), period) for r in all_clips}
    keys = period_keys(today, period, TREND_LEN[period])
    cur, prev = keys[-1], keys[-2]

    def stats(k: str) -> dict:
        ids = {r["id"] for r in clips if key_of[r["id"]] == k and r["analysable"]}
        scores = [r["overall_score"] for r in clips if r["id"] in ids and r["overall_score"] is not None]
        rates = defaultdict(lambda: [0, 0])
        for r in checks:
            if r["clip_id"] in ids and r["status"] != "not_measured":
                rates[r["check_id"]][1] += 1
                rates[r["check_id"]][0] += r["status"] == "pass"
        mvals = defaultdict(list)
        for r in metrics:
            if r["clip_id"] in ids and r["value"] is not None:
                mvals[r["metric"]].append(r["value"])
        return {"analysed": len(ids), "score": sum(scores) / len(scores) if scores else None,
                "pass_rate": {cid: p / m for cid, (p, m) in rates.items() if m},
                "metrics": {k2: sum(v) / len(v) for k2, v in mvals.items()}}

    s_cur, s_prev = stats(cur), stats(prev)
    days_cur = {r["date"] for r in all_clips if key_of[r["id"]] == cur}
    practice_days = {date.fromisoformat(r["date"]) for r in all_clips}
    streak, d = 0, today if today in practice_days else today - timedelta(days=1)
    while d in practice_days:
        streak += 1
        d -= timedelta(days=1)

    names = labels()
    check_rows = []
    for cid, rate in sorted(s_cur["pass_rate"].items(), key=lambda kv: names.get(kv[0], kv[0])):
        before = s_prev["pass_rate"].get(cid)
        delta = rate - before if before is not None else None
        check_rows.append({"id": cid, "label": names.get(cid, cid), "rate": rate, "delta": delta,
                           "arrow": arrow(delta, 0.02)})
    improved = max((r for r in check_rows if r["delta"] is not None and r["delta"] > 0.02),
                   key=lambda r: r["delta"], default=None)
    needs = min((r for r in check_rows if r["rate"] < 1), key=lambda r: r["rate"], default=None)

    series = [stats(k) for k in keys]
    charts = [{"label": "Overall score",
               "svg": _spark([(short_label(k, period), s["score"]) for k, s in zip(keys, series)], "score", None,
                             "Overall score")}]
    for m in UNITS:
        if m == "head_total_movement":
            continue
        pts = [(short_label(k, period), s["metrics"].get(m)) for k, s in zip(keys, series)]
        if any(v is not None for _, v in pts):
            charts.append({"label": m.replace("_", " ").capitalize(), "units": UNITS[m],
                           "svg": _spark(pts, UNITS[m], shared_range(m), m)})

    score_delta = (s_cur["score"] - s_prev["score"]) if s_cur["score"] is not None and s_prev["score"] is not None else None
    return {
        "locked": False, "period": period, "current": cur, "previous": prev,
        "delivery": delivery, "delivery_name": delivery_name(None if delivery == UNRECORDED else delivery),
        "deliveries": [{"id": d, "name": delivery_name(None if d == UNRECORDED else d)}
                       for d in [*DELIVERIES, UNRECORDED] if d in present],
        "analysed": s_cur["analysed"], "analysed_prev": s_prev["analysed"], "days": len(days_cur), "streak": streak,
        "score": s_cur["score"], "score_delta": score_delta, "score_arrow": arrow(score_delta, 0.5),
        "checks": check_rows,
        "most_improved": improved and {"label": improved["label"], "delta": improved["delta"]},
        "needs_work": needs and {"label": needs["label"], "rate": needs["rate"]},
        "charts": charts,
    }
