"""Chat messages for CoachMe: storage plus templated replies built from report and tracking data.

Clip results are stored by reference (clip id) and rendered for the user's *current* tier each time
they're read, so switching Free/Premium updates past messages too. Text replies (weekly summary,
drills) are stored as written, as a record of what was said at the time.
"""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from coaching import report, rules as rules_mod
from coaching.tracking import DELIVERIES, TierError, Tracker, delivery_name, iso_week

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL, role TEXT NOT NULL CHECK (role IN ('bot', 'user')),
    kind TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}', clip_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS app_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

AFTER_RESULT = ["Upload another clip", "How am I doing this week?", "Show my drills"]
PROTOCOL = {"label": "Filming guide", "href": "/protocol"}
PROTOCOLS = {"side_on": PROTOCOL, "front_on": {"label": "Front-on filming guide", "href": "/protocol/front_on"}}


def filming(mode: str | None) -> dict:
    """Upload text, tip and guide link for a camera mode (picked from the shot; docs/camera_modes.md)."""
    cam = rules_mod.camera_spec(mode)
    return {"camera": cam["name"], "upload_text": cam["upload_text"], "tip": cam["tip"],
            "link": PROTOCOLS.get(mode or "side_on", PROTOCOL)}


def shot_name(shot: str) -> str:
    return rules_mod.load()["shots"][shot]["name"]


def shot_from_text(text: str) -> str | None:
    t = text.lower()
    if re.search(r"\bdriv", t):
        return "front_foot_drive"
    if re.search(r"defen|block|forward def", t):
        return "forward_defensive"
    return None


def delivery_from_text(text: str) -> str | None:
    t = text.lower()
    if re.search(r"machine", t):
        return "bowling_machine"
    if re.search(r"side ?arm|dog ?stick|thrower", t):
        return "sidearm"
    if re.search(r"throw", t):
        return "throwdowns"
    if re.search(r"bowler|bowling", t):
        return "bowler"
    return None


class Chat:
    def __init__(self, tracker: Tracker):
        self.t = tracker
        with closing(self._conn()) as c, c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.t.path)
        c.row_factory = sqlite3.Row
        return c

    # ── settings (testing switches) ───────────────────────────────────────────────
    def setting(self, key: str, default: str = "") -> str:
        with closing(self._conn()) as c:
            row = c.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with closing(self._conn()) as c, c:
            c.execute("INSERT INTO app_settings VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                      (key, value))

    # ── storage ───────────────────────────────────────────────────────────────────
    def add(self, session_id: int, role: str, kind: str, data: dict | None = None, clip_id: int | None = None) -> int:
        with closing(self._conn()) as c, c:
            return c.execute("INSERT INTO messages (session_id, role, kind, data, clip_id) VALUES (?, ?, ?, ?, ?)",
                             (session_id, role, kind, json.dumps(data or {}), clip_id)).lastrowid

    def set_clip(self, message_id: int, clip_id: int) -> None:
        with closing(self._conn()) as c, c:
            c.execute("UPDATE messages SET clip_id = ? WHERE id = ?", (clip_id, message_id))

    def delete_clip_messages(self, clip_id: int) -> None:
        with closing(self._conn()) as c, c:
            c.execute("DELETE FROM messages WHERE clip_id = ?", (clip_id,))

    def delete_session_messages(self, session_id: int) -> None:
        with closing(self._conn()) as c, c:
            c.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    def messages(self, session_id: int, tier: str, after_id: int = 0) -> list[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id",
                             (session_id, after_id)).fetchall()
        return [self.render(r, tier) for r in rows]

    def render(self, row: sqlite3.Row, tier: str) -> dict:
        data = json.loads(row["data"])
        if row["kind"] in ("result", "cant") and row["clip_id"]:
            data = self.result_payload(row["clip_id"], tier) or {"text": "This clip's report is no longer available."}
        return {"id": row["id"], "role": row["role"], "kind": row["kind"], "data": data,
                "clip_id": row["clip_id"], "created_at": row["created_at"]}

    # ── session start ─────────────────────────────────────────────────────────────
    def start(self, session_id: int, shot: str, delivery: str) -> None:
        self.add(session_id, "bot", "text", {"text": "Hi! What are you working on today?"})
        self.add(session_id, "user", "text", {"text": shot_name(shot)})
        self.add(session_id, "bot", "text", {"text": "What are you facing today?"})
        self.add(session_id, "user", "text", {"text": DELIVERIES[delivery]})
        f = filming(rules_mod.camera_mode(shot))
        self.add(session_id, "bot", "upload", {
            "text": f"Great, upload your clip. {f['upload_text']}",
            "tip": f["tip"], "link": f["link"], "camera": f["camera"], "shot": shot_name(shot)})

    def _camera_mode(self, session_id: int) -> str | None:
        with closing(sqlite3.connect(self.t.path)) as c:
            row = c.execute("SELECT camera_mode FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row[0] if row else None

    # ── clip results ──────────────────────────────────────────────────────────────
    def _analysis(self, clip_id: int) -> dict | None:
        with closing(sqlite3.connect(self.t.path)) as c:
            row = c.execute("SELECT report_dir FROM clips WHERE id = ?", (clip_id,)).fetchone()
        if not row or not row[0]:
            return None
        f = Path(row[0]) / "report.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    def result_payload(self, clip_id: int, tier: str) -> dict | None:
        a = self._analysis(clip_id)
        if a is None:
            return None
        v = report.view(a, tier)
        show = set(rules_mod.load()["tiers"][tier]["show"])
        if not v["analysable"]:
            return {
                "intro": "I couldn't analyse this clip, so there are no corrections for it this time. That's down "
                         "to the recording and says nothing about your batting. Here's what got in the way:",
                "problems": [{"reason": p["reason"], "tip": p["tip"]} for p in v["cant_analyse"]],
                "outro": "This clip doesn't count towards your weekly limit.",
                "link": PROTOCOL, "chips": ["Upload another clip", "How am I doing this week?"],
            }
        checks = [{"label": c.get("label", c["id"]), "status": c["status"], "line": c["message"]}
                  for c in a["checks"]] if "check_list" in show else None
        limit = rules_mod.load()["tiers"][tier]["max_corrections"]
        corrections = v["corrections"] if limit else v["corrections"][:2]
        hint = (a["shot"].get("hint") or {})
        dym = hint.get("did_you_mean")
        return {
            "shot": a["shot"]["name"], "score": v["overall_score"],
            "delivery": delivery_name(a["delivery"]) if a.get("delivery") else None,
            "passed": a["checks_passed"], "measured": a["checks_measured"],
            "checks": checks, "corrections": corrections,
            "more_in_drills": max(0, len(v["corrections"]) - len(corrections)),
            "locked": v["hidden_corrections"] if v["hidden_corrections"] else 0,
            "contact": f"/media/contact/{clip_id}" if "contact_frame" in show and a.get("contact_image") else None,
            "preview": f"/media/preview/{clip_id}" if "skeleton_preview" in show and a.get("preview_image") else None,
            "did_you_mean": shot_name(dym) if dym else None,
            "overridden": a.get("guard_overridden", False),
            "footnote": "Targets are placeholders until a coach sets them.",
            "chips": AFTER_RESULT,
        }

    # ── templated replies ─────────────────────────────────────────────────────────
    def limit_reached(self, session_id: int, used: int, limit: int) -> None:
        self.add(session_id, "bot", "text", {
            "text": f"You've used all {limit} free clips for this week ({used} of {limit}). Your allowance resets "
                    "on Monday. Premium gives you unlimited clips, every correction and your progress charts.",
            "locked": {"title": "Unlimited clips with Premium", "text": "Upload as many clips as you like."}})

    def error(self, session_id: int, err: str) -> None:
        self.add(session_id, "bot", "text", {
            "text": f"I couldn't read that video ({err}). Try the original file from your phone's camera app "
                    "(MP4 or MOV usually works best).", "chips": ["Upload another clip"]})

    def reply(self, session_id: int, user_name: str, text: str) -> None:
        """Store the user's message and a templated reply."""
        self.add(session_id, "user", "text", {"text": text})
        t = text.lower()
        if re.search(r"week|doing|progress", t):
            self.weekly(session_id, user_name)
        elif re.search(r"drill", t):
            self.drills(session_id, user_name)
        elif re.search(r"upload|another|clip|video", t):
            f = filming(self._camera_mode(session_id))
            self.add(session_id, "bot", "upload", {"text": "Sure, upload your next clip whenever you're ready.",
                                                    "tip": f["tip"], "link": f["link"], "camera": f["camera"]})
        else:
            s = shot_from_text(text)
            msg = ("Each session sticks to one shot. To work on a "
                   f"{shot_name(s)}, start a new session from the sidebar." if s else
                   "I can analyse your clips, sum up your week or list your drills. What would you like?")
            self.add(session_id, "bot", "text", {"text": msg, "chips": AFTER_RESULT})

    def weekly(self, session_id: int, user_name: str) -> None:
        u = self.t.user(user_name)
        week = iso_week(date.today())
        try:
            rows = self.t.weekly(user_name, week)
        except TierError:
            used = self.t.clips_this_week(u["id"], week)
            limit = rules_mod.load()["tiers"]["free"]["max_clips_per_week"]
            self.add(session_id, "bot", "text", {
                "text": f"Your weekly summary is part of Premium. So far this week you've had {used} of your "
                        f"{limit} free clips analysed.",
                "locked": {"title": "See your week with Premium",
                           "text": "Average score, pass rate per check and how they changed since last week."},
                "chips": ["Upload another clip"]})
            return
        lines = []
        total = sum(r["current"]["analysed"] for r in rows)
        if not total:
            self.add(session_id, "bot", "text", {"text": "No analysed clips yet this week. Upload one and I'll "
                                                          "start tracking how you're doing.",
                                                  "chips": ["Upload another clip"]})
            return
        for r in rows:
            cur, prev = r["current"], r["previous"]
            if not cur["analysed"]:
                continue
            name = f"{shot_name(r['shot'])} vs {delivery_name(r['delivery']).lower()}"
            sc = f"average score {cur['score']:.0f}"
            if r["score_change"] is not None:
                d = r["score_change"]
                sc += f" ({'up' if d > 0.5 else 'down' if d < -0.5 else 'level'} {abs(d):.0f} on last week)" \
                    if abs(d) > 0.5 else " (level with last week)"
            rates = {cid: pr for cid, pr in cur["pass_rate"].items() if pr is not None}
            labels = {c["id"]: c["label"] for c in rules_mod.load()["shots"][r["shot"]]["checks"]}
            best = max(rates, key=rates.get) if rates else None
            worst = min(rates, key=rates.get) if rates else None
            line = f"{name}: {cur['analysed']} clip{'s' * (cur['analysed'] != 1)} analysed, {sc}."
            if best is not None:
                line += f" Strongest: {labels[best].lower()} ({rates[best]:.0%} of clips)."
            if worst is not None and worst != best and rates[worst] < 1:
                line += f" Needs work: {labels[worst].lower()} ({rates[worst]:.0%})."
            lines.append(line)
        self.add(session_id, "bot", "text", {"text": f"Here's your week so far ({week}):", "lines": lines,
                                              "footnote": "Each line is only compared with your sessions against the "
                                                          "same kind of delivery.",
                                              "chips": ["Upload another clip", "Show my drills"]})

    def drills(self, session_id: int, user_name: str) -> None:
        u = self.t.user(user_name)
        with closing(sqlite3.connect(self.t.path)) as c:
            row = c.execute("SELECT id FROM clips WHERE session_id = ? AND analysable = 1 ORDER BY id DESC LIMIT 1",
                            (session_id,)).fetchone()
        if not row:
            self.add(session_id, "bot", "text", {"text": "Upload a clip first and I'll suggest drills for whatever "
                                                          "needs work.", "chips": ["Upload another clip"]})
            return
        a = self._analysis(row[0])
        v = report.view(a, u["tier"])
        if not rules_mod.load()["tiers"][u["tier"]]["drills"]:
            top = v["corrections"][0]["message"] if v["corrections"] else "every free check passed"
            self.add(session_id, "bot", "text", {
                "text": f"Drills are part of Premium. Your top correction from your last clip: {top}",
                "locked": {"title": "Unlock drills with Premium", "text": "A drill for every correction."},
                "chips": ["Upload another clip"]})
            return
        items = [f"{c['label']}: {c['drill']}" for c in v["corrections"] if c["drill"]]
        if not items:
            self.add(session_id, "bot", "text", {"text": "Nothing to drill from your last clip: every check passed.",
                                                  "chips": ["Upload another clip"]})
            return
        self.add(session_id, "bot", "text", {"text": "Drills from your last clip, most important first:",
                                              "lines": items, "footnote": "Drills are placeholders until a coach sets them.",
                                              "chips": ["Upload another clip", "How am I doing this week?"]})
