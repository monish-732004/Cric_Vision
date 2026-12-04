"""Persist coaching session data per student using SQLite."""
from __future__ import annotations
import logging
import sqlite3
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

DEFAULT_DB = Path("data/sessions.sqlite")


class SessionTracker:
    """SQLite-backed session storage. Auto-creates DB on first use."""

    def __init__(self, db_path: str = str(DEFAULT_DB)):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_name    TEXT NOT NULL,
                    date            TEXT NOT NULL,
                    skill           TEXT NOT NULL,
                    overall_score   REAL NOT NULL,
                    phase_setup     REAL DEFAULT 0,
                    phase_backlift  REAL DEFAULT 0,
                    phase_contact   REAL DEFAULT 0,
                    phase_follow    REAL DEFAULT 0,
                    notes           TEXT DEFAULT '',
                    created_at      TEXT DEFAULT (datetime('now'))
                )
            """)
            conn.commit()

    def log_session(
        self,
        student_name: str,
        skill: str,
        overall_score: float,
        phase_scores: dict,
        date: str,
        notes: str = "",
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO sessions
                   (student_name, date, skill, overall_score,
                    phase_setup, phase_backlift, phase_contact, phase_follow, notes)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    student_name, date, skill, float(overall_score),
                    float(phase_scores.get("Setup/Guard",    0)),
                    float(phase_scores.get("Backlift/Load",  0)),
                    float(phase_scores.get("Contact/Release",0)),
                    float(phase_scores.get("Follow-Through", 0)),
                    notes,
                ),
            )
            conn.commit()
        logger.info("Logged session: %s / %s / %.0f%%", student_name, skill, overall_score)

    def get_sessions(self, student_name: str) -> List[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE student_name = ? ORDER BY date ASC",
                (student_name,),
            ).fetchall()
        return [
            {
                "date":          r["date"],
                "skill":         r["skill"],
                "overall_score": r["overall_score"],
                "phase_scores": {
                    "Setup/Guard":     r["phase_setup"],
                    "Backlift/Load":   r["phase_backlift"],
                    "Contact/Release": r["phase_contact"],
                    "Follow-Through":  r["phase_follow"],
                },
                "notes": r["notes"],
            }
            for r in rows
        ]

    def get_student_list(self) -> List[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT DISTINCT student_name FROM sessions ORDER BY student_name").fetchall()
        return [r["student_name"] for r in rows]

    def compute_mastery_status(self, sessions: List[dict]) -> dict:
        from collections import defaultdict
        skill_sessions: dict[str, list] = defaultdict(list)
        for s in sessions:
            skill_sessions[s["skill"]].append(s["overall_score"])

        result = {}
        for skill, scores in skill_sessions.items():
            last3 = scores[-3:]
            mastered = len(last3) >= 3 and all(s >= 80 for s in last3)
            result[skill] = {
                "mastered":       mastered,
                "latest_score":   float(scores[-1]) if scores else 0.0,
                "session_count":  len(scores),
            }
        return result
