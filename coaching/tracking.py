"""Progress tracking in SQLite (data/cricvision.db) with free/premium limits.

Commands (py -3 -m coaching.tracking <command> ...):
    add-user NAME [--tier free|premium] [--batter right|left]
    set-tier NAME free|premium
    start-session NAME [--shot SHOT] [--delivery TYPE] [--date YYYY-MM-DD]   "What are you practising today?"
    add-clip NAME VIDEO [--session ID] [--date YYYY-MM-DD] [--pose-model lite|full|heavy]
    weekly NAME [--week YYYY-Www] [--shot SHOT] [--delivery TYPE]               premium only
    monthly NAME [--weeks 5] [--shot SHOT] [--delivery TYPE] [--out FILE]       premium only; HTML trend charts
    list NAME

Every clip in a session inherits the session's shot and delivery type (bowler, bowling machine,
throwdowns, sidearm). Summaries and trends only ever compare clips with the same shot AND the same
delivery type, because technique changes between delivery methods (Peploe, King & Harland 2014;
docs/research_findings.md). Sessions from before delivery was recorded form their own
"not recorded" group. Free users can add at most
`max_clips_per_week` analysed clips per ISO week (rules.yaml -> tiers). Clips the engine
couldn't analyse are stored but don't count towards that limit, and never count in averages.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from coaching import BASE_DIR, rules as rules_mod, settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
    tier TEXT NOT NULL DEFAULT 'free' CHECK (tier IN ('free', 'premium')),
    batter TEXT NOT NULL DEFAULT 'right' CHECK (batter IN ('right', 'left')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    date TEXT NOT NULL, shot TEXT NOT NULL, delivery TEXT, camera_mode TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES sessions(id),
    user_id INTEGER NOT NULL REFERENCES users(id), date TEXT NOT NULL, iso_week TEXT NOT NULL,
    shot TEXT NOT NULL, delivery TEXT, video_path TEXT NOT NULL, analysable INTEGER NOT NULL,
    cant_analyse TEXT, overall_score REAL, report_dir TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS metrics (
    clip_id INTEGER NOT NULL REFERENCES clips(id), metric TEXT NOT NULL, value REAL,
    PRIMARY KEY (clip_id, metric));
CREATE TABLE IF NOT EXISTS check_results (
    clip_id INTEGER NOT NULL REFERENCES clips(id), check_id TEXT NOT NULL, status TEXT NOT NULL, value REAL,
    PRIMARY KEY (clip_id, check_id));
CREATE INDEX IF NOT EXISTS clips_user_week ON clips(user_id, iso_week);
"""

DELIVERIES = {"bowler": "Bowler", "bowling_machine": "Bowling machine", "throwdowns": "Throwdowns",
              "sidearm": "Sidearm"}


def delivery_name(delivery: str | None) -> str:
    return DELIVERIES.get(delivery, "Delivery not recorded")


class TierError(Exception):
    """An action the user's tier doesn't allow."""


def iso_week(d: str | date) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def week_start(week: str) -> date:
    y, w = week.split("-W")
    return date.fromisocalendar(int(y), int(w), 1)


def shift_week(week: str, n: int) -> str:
    return iso_week(week_start(week) + timedelta(weeks=n))


class Tracker:
    def __init__(self, db_path: str | Path | None = None):
        self.path = Path(db_path) if db_path else BASE_DIR / settings()["database"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.executescript(SCHEMA)
            for table in ("sessions", "clips"):    # databases made before delivery type existed
                if "delivery" not in {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN delivery TEXT")
            if "camera_mode" not in {r["name"] for r in c.execute("PRAGMA table_info(sessions)")}:
                # Databases made before camera modes: the mode follows from the shot, so fill it in.
                c.execute("ALTER TABLE sessions ADD COLUMN camera_mode TEXT")
                for (shot,) in c.execute("SELECT DISTINCT shot FROM sessions").fetchall():
                    if shot in rules_mod.load()["shots"]:
                        c.execute("UPDATE sessions SET camera_mode = ? WHERE shot = ?", (rules_mod.camera_mode(shot), shot))

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    # ── users and sessions ────────────────────────────────────────────────────────
    def add_user(self, name: str, tier: str = "free", batter: str = "right") -> int:
        with closing(self._conn()) as c, c:
            if c.execute("SELECT 1 FROM users WHERE name = ?", (name,)).fetchone():
                raise ValueError(f"a user called {name!r} already exists")
            return c.execute("INSERT INTO users (name, tier, batter) VALUES (?, ?, ?)", (name, tier, batter)).lastrowid

    def set_tier(self, name: str, tier: str) -> None:
        with closing(self._conn()) as c, c:
            if c.execute("UPDATE users SET tier = ? WHERE name = ?", (tier, name)).rowcount == 0:
                raise KeyError(f"no user called {name!r}")

    def user(self, name: str) -> sqlite3.Row:
        with closing(self._conn()) as c:
            row = c.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"no user called {name!r}; create it with add-user")
        return row

    def start_session(self, name: str, shot: str, day: str | None = None, *, delivery: str) -> int:
        if shot not in rules_mod.shots():
            raise ValueError(f"shot must be one of {rules_mod.shots()}")
        if delivery not in DELIVERIES:
            raise ValueError(f"delivery must be one of {list(DELIVERIES)}")
        u = self.user(name)
        with closing(self._conn()) as c, c:
            return c.execute("INSERT INTO sessions (user_id, date, shot, delivery, camera_mode) VALUES (?, ?, ?, ?, ?)",
                             (u["id"], day or date.today().isoformat(), shot, delivery,
                              rules_mod.camera_mode(shot))).lastrowid

    def session(self, name: str, session_id: int | None = None) -> sqlite3.Row:
        u = self.user(name)
        with closing(self._conn()) as c:
            if session_id is None:
                row = c.execute("SELECT * FROM sessions WHERE user_id = ? ORDER BY date DESC, id DESC LIMIT 1",
                                (u["id"],)).fetchone()
            else:
                row = c.execute("SELECT * FROM sessions WHERE id = ? AND user_id = ?", (session_id, u["id"])).fetchone()
        if row is None:
            raise KeyError("no session found; start one with start-session")
        return row

    def clips_this_week(self, user_id: int, week: str) -> int:
        """Analysed clips that count towards the free weekly limit."""
        with closing(self._conn()) as c:
            return c.execute("SELECT COUNT(*) FROM clips WHERE user_id = ? AND iso_week = ? AND analysable = 1",
                             (user_id, week)).fetchone()[0]

    # ── clips ─────────────────────────────────────────────────────────────────────
    def add_clip(self, name: str, video: str | Path, session_id: int | None = None, day: str | None = None,
                 model: str | None = None, analysis: dict | None = None, progress=None,
                 ignore_guard: bool = False, preview: bool = False) -> dict:
        """Analyse a clip (unless `analysis` is supplied, e.g. by tests) and store it.

        Returns {"clip_id", "view", "report"}; raises TierError if a free user is over the weekly limit.
        """
        from coaching import report
        u = self.user(name)
        s = self.session(name, session_id)
        day = day or s["date"]
        week = iso_week(day)
        limit = rules_mod.load()["tiers"][u["tier"]]["max_clips_per_week"]
        if limit is not None and self.clips_this_week(u["id"], week) >= limit:
            raise TierError(f"{name} has used all {limit} free clips for week {week}. Upgrade to Premium for "
                            "unlimited clips, or wait until next week.")

        with closing(self._conn()) as c, c:
            clip_id = c.execute(
                "INSERT INTO clips (session_id, user_id, date, iso_week, shot, delivery, video_path, analysable) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                (s["id"], u["id"], day, week, s["shot"], s["delivery"], str(Path(video).resolve()))
            ).lastrowid
        out_dir = BASE_DIR / "data" / "coaching" / "reports" / self.path.stem / f"user{u['id']}" / f"clip{clip_id}"
        if analysis is None:
            try:
                analysis = report.analyse(video, s["shot"], u["batter"], out_dir, model=model, progress=progress,
                                          ignore_guard=ignore_guard, preview=preview, delivery=s["delivery"])
            except Exception:
                self.delete_clip(clip_id)          # don't leave a half-created clip behind
                raise
        else:
            analysis = {**analysis, "out_dir": str(out_dir), "delivery": s["delivery"]}
            out_dir.mkdir(parents=True, exist_ok=True)
        v = report.write(analysis, u["tier"])
        with closing(self._conn()) as c, c:
            c.execute("UPDATE clips SET analysable = ?, cant_analyse = ?, overall_score = ?, report_dir = ? WHERE id = ?",
                      (int(analysis["analysable"]), json.dumps(analysis["cant_analyse"]),
                       analysis["overall_score"], str(out_dir), clip_id))
            if analysis["analysable"]:
                c.executemany("INSERT INTO metrics VALUES (?, ?, ?)",
                              [(clip_id, k, m["value"]) for k, m in analysis["metrics"].items()])
                c.executemany("INSERT INTO check_results VALUES (?, ?, ?, ?)",
                              [(clip_id, ch["id"], ch["status"], ch["value"]) for ch in analysis["checks"]])
        return {"clip_id": clip_id, "view": v, "report": str(out_dir / "report.html"), "analysis": analysis}

    # ── deleting ──────────────────────────────────────────────────────────────────
    def delete_clip(self, clip_id: int, managed_dir: str | Path | None = None) -> None:
        """Remove a clip, its metrics, report folder and raw landmarks. The video file itself is deleted
        only if it lives inside `managed_dir` (e.g. the web app's upload folder), never a user's own file."""
        import hashlib
        import shutil
        from coaching.pose import LANDMARK_DIR
        with closing(self._conn()) as c, c:
            row = c.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
            if row is None:
                raise KeyError(f"no clip {clip_id}")
            c.execute("DELETE FROM metrics WHERE clip_id = ?", (clip_id,))
            c.execute("DELETE FROM check_results WHERE clip_id = ?", (clip_id,))
            c.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
        video = Path(row["video_path"])
        key = hashlib.sha1(str(video).encode("utf-8")).hexdigest()[:8]
        for f in LANDMARK_DIR.glob(f"{video.stem}_{key}_*"):
            f.unlink(missing_ok=True)
        if row["report_dir"] and Path(row["report_dir"]).is_dir():
            shutil.rmtree(row["report_dir"], ignore_errors=True)
        if managed_dir and video.resolve().is_relative_to(Path(managed_dir).resolve()):
            video.unlink(missing_ok=True)

    def delete_session(self, session_id: int, managed_dir: str | Path | None = None) -> None:
        with closing(self._conn()) as c:
            ids = [r[0] for r in c.execute("SELECT id FROM clips WHERE session_id = ?", (session_id,))]
        for cid in ids:
            self.delete_clip(cid, managed_dir)
        with closing(self._conn()) as c, c:
            c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def list_clips(self, name: str) -> list[sqlite3.Row]:
        u = self.user(name)
        with closing(self._conn()) as c:
            return c.execute("SELECT * FROM clips WHERE user_id = ? ORDER BY date, id", (u["id"],)).fetchall()

    # ── summaries ─────────────────────────────────────────────────────────────────
    def _require_progress(self, u: sqlite3.Row) -> None:
        if not rules_mod.load()["tiers"][u["tier"]]["progress"]:
            raise TierError("Weekly and monthly progress are Premium features.")

    def week_stats(self, user_id: int, week: str, shot: str, delivery: str | None) -> dict:
        """One week of one shot against one delivery type (`delivery` None = sessions that never recorded it)."""
        where = "k.user_id = ? AND k.iso_week = ? AND k.shot = ? AND k.delivery IS ?"
        args = (user_id, week, shot, delivery)
        with closing(self._conn()) as c:
            counts = c.execute("SELECT COUNT(*) AS n, SUM(analysable) AS ok, AVG(CASE WHEN analysable = 1 "
                               f"THEN overall_score END) AS score FROM clips k WHERE {where}", args).fetchone()
            metrics = {r["metric"]: (r["avg"], r["n"]) for r in c.execute(
                "SELECT m.metric, AVG(m.value) AS avg, COUNT(m.value) AS n FROM metrics m JOIN clips k ON k.id = m.clip_id "
                f"WHERE {where} AND k.analysable = 1 GROUP BY m.metric", args)}
            checks = {r["check_id"]: (r["passed"], r["measured"]) for r in c.execute(
                "SELECT r.check_id, SUM(r.status = 'pass') AS passed, SUM(r.status != 'not_measured') AS measured "
                "FROM check_results r JOIN clips k ON k.id = r.clip_id "
                f"WHERE {where} AND k.analysable = 1 GROUP BY r.check_id", args)}
        return {"week": week, "clips": counts["n"], "analysed": counts["ok"] or 0, "score": counts["score"],
                "metrics": {k: v[0] for k, v in metrics.items()},
                "pass_rate": {k: (p / m if m else None) for k, (p, m) in checks.items()},
                "checks_measured": {k: m for k, (p, m) in checks.items()}}

    def _groups(self, user_id: int, shot: str | None, delivery: str | None) -> list[tuple[str, str | None]]:
        """The (shot, delivery) pairs the user has clips for, optionally narrowed to one shot / delivery."""
        with closing(self._conn()) as c:
            pairs = [(r[0], r[1]) for r in c.execute(
                "SELECT DISTINCT shot, delivery FROM clips WHERE user_id = ? ORDER BY shot, delivery", (user_id,))]
        return [(s, d) for s, d in pairs if (shot is None or s == shot) and (delivery is None or d == delivery)]

    def weekly(self, name: str, week: str | None = None, shot: str | None = None,
               delivery: str | None = None) -> list[dict]:
        """This week's averages and pass rates per shot and delivery type, with the change from the previous
        week against the same delivery type."""
        u = self.user(name)
        self._require_progress(u)
        week = week or iso_week(date.today())
        out = []
        for s, d in self._groups(u["id"], shot, delivery):
            cur, prev = self.week_stats(u["id"], week, s, d), self.week_stats(u["id"], shift_week(week, -1), s, d)
            out.append({"shot": s, "delivery": d, "current": cur, "previous": prev,
                        "metric_change": {k: (v - prev["metrics"][k]) if v is not None and prev["metrics"].get(k) is not None
                                          else None for k, v in cur["metrics"].items()},
                        "pass_rate_change": {k: (v - prev["pass_rate"][k]) if v is not None and prev["pass_rate"].get(k) is not None
                                             else None for k, v in cur["pass_rate"].items()},
                        "score_change": (cur["score"] - prev["score"]) if cur["score"] is not None and prev["score"] is not None else None})
        return out

    def trend(self, name: str, weeks: int = 5, end_week: str | None = None, shot: str | None = None,
              delivery: str | None = None) -> dict[tuple[str, str | None], list[dict]]:
        """Weekly stats keyed by (shot, delivery); each series only ever mixes one delivery type."""
        u = self.user(name)
        self._require_progress(u)
        end_week = end_week or iso_week(date.today())
        span = [shift_week(end_week, -i) for i in range(weeks - 1, -1, -1)]
        return {(s, d): [self.week_stats(u["id"], w, s, d) for w in span]
                for s, d in self._groups(u["id"], shot, delivery)}


# ── Text output ────────────────────────────────────────────────────────────────────

def _num(v, units, signed=False):
    if v is None:
        return "-"
    if units == "degrees":
        return f"{v:+.0f}°" if signed else f"{v:.0f}°"
    return f"{v:+.2f}" if signed else f"{v:.2f}"


def print_weekly(name: str, rows: list[dict]) -> None:
    from coaching.metrics import UNITS
    rules = rules_mod.load()
    if not rows:
        print(f"No clips for {name} yet.")
    for r in rows:
        cur, prev = r["current"], r["previous"]
        print(f"\n{rules['shots'][r['shot']]['name']} vs {delivery_name(r['delivery']).lower()} - week {cur['week']} "
              f"({cur['analysed']} analysed of {cur['clips']} clips; previous week {prev['analysed']})")
        sc = "-" if cur["score"] is None else f"{cur['score']:.0f}"
        ch = "" if r["score_change"] is None else f" ({r['score_change']:+.0f} vs previous week)"
        print(f"  Average score: {sc}{ch}")
        print("  Pass rate per check:")
        for check in rules["shots"][r["shot"]]["checks"]:
            pr = cur["pass_rate"].get(check["id"])
            d = r["pass_rate_change"].get(check["id"])
            print(f"    {check['id']:<18} {'-' if pr is None else f'{pr:.0%}':>5}"
                  + ("" if d is None else f"  ({d * 100:+.0f} pts)"))
        print("  Average per metric:" + ("" if cur["metrics"] else " no analysed clips this week"))
        for k, v in cur["metrics"].items():
            d = r["metric_change"].get(k)
            print(f"    {k:<24} {_num(v, UNITS[k]):>7}" + ("" if d is None else f"  ({_num(d, UNITS[k], True)})"))


# ── HTML progress page ─────────────────────────────────────────────────────────────

def _spark(points: list[tuple[str, float | None]], units: str, good: list | None, label: str) -> str:
    """Small single-series SVG line chart: one axis, the placeholder good range shaded, hover titles."""
    W, H, L, R, T, B = 300, 132, 40, 10, 12, 24
    vals = [v for _, v in points if v is not None]
    if not vals:
        return f'<p class="meta">No analysed clips for {html.escape(label)} in this period.</p>'
    lo, hi = min(vals), max(vals)
    if good:
        lo = min(lo, *(g for g in good if g is not None))
        hi = max(hi, *(g for g in good if g is not None))
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.12
    lo, hi = lo - pad, hi + pad
    x = lambda i: L + (W - L - R) * (i / max(1, len(points) - 1))
    y = lambda v: T + (H - T - B) * (1 - (v - lo) / (hi - lo))
    fmt = (lambda v: f"{v:.0f}°") if units == "degrees" else (lambda v: f"{v:.0f}") if units == "score" else (lambda v: f"{v:.2f}")
    parts = []
    if good:
        g0 = good[0] if good[0] is not None else lo
        g1 = good[1] if good[1] is not None else hi
        parts.append(f'<rect x="{L}" y="{y(g1):.1f}" width="{W - L - R}" height="{max(0, y(g0) - y(g1)):.1f}" '
                     f'fill="var(--accent-soft)"><title>Placeholder good range</title></rect>')
    for v in (lo + pad, hi - pad):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)" stroke-width="1"/>'
                     f'<text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="var(--muted)" font-size="11">{fmt(v)}</text>')
    path, seg = [], []
    for i, (_, v) in enumerate(points):
        if v is None:
            if seg:
                path.append(seg)
            seg = []
        else:
            seg.append(f"{x(i):.1f},{y(v):.1f}")
    if seg:
        path.append(seg)
    for s in path:
        if len(s) > 1:
            parts.append(f'<polyline points="{" ".join(s)}" fill="none" stroke="var(--accent)" stroke-width="2" '
                         f'stroke-linejoin="round" stroke-linecap="round"/>')
    for i, (wk, v) in enumerate(points):
        parts.append(f'<text x="{x(i):.1f}" y="{H - 6}" text-anchor="middle" fill="var(--muted)" font-size="11">{wk[-3:]}</text>')
        if v is not None:
            last = i == max(j for j, (_, vv) in enumerate(points) if vv is not None)
            parts.append(f'<g class="pt"><circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="12" fill="transparent"/>'
                         f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="{5 if last else 4}" fill="var(--accent)" '
                         f'stroke="var(--surface)" stroke-width="2"/><title>{html.escape(wk)}: {fmt(v)}</title></g>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)} by week" '
            f'style="width:100%;height:auto;display:block">{"".join(parts)}</svg>')


def render_progress(name: str, trend: dict) -> str:
    from coaching.metrics import UNITS
    from coaching.report import CSS
    rules = rules_mod.load()
    e = html.escape
    sections = []
    for (shot, delivery), weeks in trend.items():
        spec = rules["shots"][shot]
        ranges = {c["metric"]: c["good_range"] for c in spec["checks"]}
        cards = [("Average score", _spark([(w["week"], w["score"]) for w in weeks], "score", None, "Average score"))]
        for metric in UNITS:
            if metric == "head_total_movement":
                continue
            pts = [(w["week"], w["metrics"].get(metric)) for w in weeks]
            cards.append((metric.replace("_", " ").capitalize() + f" ({UNITS[metric]})",
                          _spark(pts, UNITS[metric], ranges.get(metric), metric)))
        grid = "".join(f'<figure class="panel"><figcaption class="eyebrow">{e(t)}</figcaption>{svg}</figure>' for t, svg in cards)
        head = "".join(f"<th>{e(w['week'])}</th>" for w in weeks)
        def row(label: str, cells: list[str]) -> str:
            return f'<tr><td>{e(label)}</td>{"".join(f"<td class=\"num\">{c}</td>" for c in cells)}</tr>'

        rows = [row("Clips analysed / filmed", [f"{w['analysed']}/{w['clips']}" for w in weeks]),
                row("Average score", ["—" if w["score"] is None else f"{w['score']:.0f}" for w in weeks])]
        for c in spec["checks"]:
            rates = [w["pass_rate"].get(c["id"]) for w in weeks]
            rows.append(row(f"{c['id'].replace('_', ' ')} pass rate", ["—" if r is None else f"{r:.0%}" for r in rates]))
        table = f'<div class="scroll"><table><tr><th>Week</th>{head}</tr>{"".join(rows)}</table></div>'
        sections.append(f'<section class="head"><h2>{e(spec["name"])} · {e(delivery_name(delivery))}</h2></section>'
                        f'<div class="trend">{grid}</div><section class="panel"><span class="eyebrow">Weekly table</span>{table}</section>')
    span = next(iter(trend.values())) if trend else []
    period = f"{span[0]['week']} to {span[-1]['week']}" if span else ""
    extra = (".trend { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }"
             ".trend figure { gap: 8px; } .pt:hover circle:last-of-type { r: 6; }")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{e(name)} Progress</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@600&family=IBM+Plex+Mono:wght@400&family=Source+Sans+3:wght@400;600&display=swap">
<style>{CSS}{extra}</style></head><body><main>
<header class="head"><span class="eyebrow">CricVision · monthly trend</span><h1>{e(name)}'s progress</h1>
<div class="meta">Weekly averages, {e(period)}, one section per shot and delivery type (technique differs between deliveries, so they are never mixed). Shaded bands are the placeholder good ranges, which are not coach-set yet. Clips the engine couldn't analyse are left out.</div></header>
{"".join(sections) or '<p class="meta">No clips yet.</p>'}
</main></body></html>"""


# ── CLI ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", help="SQLite file (default from coaching/settings.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add-user"); p.add_argument("name"); p.add_argument("--tier", choices=["free", "premium"], default="free")
    p.add_argument("--batter", choices=["right", "left"], default="right")
    p = sub.add_parser("set-tier"); p.add_argument("name"); p.add_argument("tier", choices=["free", "premium"])
    p = sub.add_parser("start-session"); p.add_argument("name"); p.add_argument("--shot", choices=rules_mod.shots())
    p.add_argument("--delivery", choices=list(DELIVERIES)); p.add_argument("--date")
    p = sub.add_parser("add-clip"); p.add_argument("name"); p.add_argument("video"); p.add_argument("--session", type=int)
    p.add_argument("--date"); p.add_argument("--pose-model", choices=["lite", "full", "heavy"])
    p = sub.add_parser("weekly"); p.add_argument("name"); p.add_argument("--week"); p.add_argument("--shot", choices=rules_mod.shots())
    p.add_argument("--delivery", choices=list(DELIVERIES))
    p = sub.add_parser("monthly"); p.add_argument("name"); p.add_argument("--weeks", type=int, default=5)
    p.add_argument("--end-week"); p.add_argument("--shot", choices=rules_mod.shots())
    p.add_argument("--delivery", choices=list(DELIVERIES)); p.add_argument("--out")
    p = sub.add_parser("list"); p.add_argument("name")
    args = ap.parse_args()
    t = Tracker(args.db)
    try:
        if args.cmd == "add-user":
            print(f"Added {args.name} (id {t.add_user(args.name, args.tier, args.batter)}, {args.tier}).")
        elif args.cmd == "set-tier":
            t.set_tier(args.name, args.tier); print(f"{args.name} is now {args.tier}.")
        elif args.cmd == "start-session":
            shot = args.shot
            if not shot:
                shots = rules_mod.shots()
                if not sys.stdin.isatty():
                    raise SystemExit(f"Choose a shot with --shot ({', '.join(shots)}).")
                print("What are you practising today?")
                for i, s in enumerate(shots, 1):
                    print(f"  {i}. {rules_mod.load()['shots'][s]['name']}")
                try:
                    a = input("> ").strip()
                except EOFError:
                    raise SystemExit("No answer given; use --shot.") from None
                if not (a.isdigit() and 1 <= int(a) <= len(shots)):
                    raise SystemExit("Please answer with one of the numbers.")
                shot = shots[int(a) - 1]
            delivery = args.delivery
            if not delivery:
                if not sys.stdin.isatty():
                    raise SystemExit(f"Choose a delivery type with --delivery ({', '.join(DELIVERIES)}).")
                print("What are you facing today?")
                for i, d in enumerate(DELIVERIES.values(), 1):
                    print(f"  {i}. {d}")
                try:
                    a = input("> ").strip()
                except EOFError:
                    raise SystemExit("No answer given; use --delivery.") from None
                if not (a.isdigit() and 1 <= int(a) <= len(DELIVERIES)):
                    raise SystemExit("Please answer with one of the numbers.")
                delivery = list(DELIVERIES)[int(a) - 1]
            sid = t.start_session(args.name, shot, args.date, delivery=delivery)
            cam = rules_mod.camera_spec(rules_mod.camera_mode(shot))
            print(f"Session {sid}: {rules_mod.load()['shots'][shot]['name']} vs {DELIVERIES[delivery].lower()}. "
                  "Clips you add now use this shot and delivery type.")
            print(f"Camera: {cam['name']}. {cam['upload_text']} {cam['tip']}")
        elif args.cmd == "add-clip":
            r = t.add_clip(args.name, args.video, args.session, args.date, args.pose_model)
            v = r["view"]
            if not v["analysable"]:
                print(f"Clip {r['clip_id']}: couldn't analyse this clip (doesn't count towards the weekly limit).")
                for p in v["cant_analyse"]:
                    print(f"  - {p['reason']}\n    Tip: {p['tip']}")
            else:
                print(f"Clip {r['clip_id']} - {v['shot']}: score {v['overall_score']}")
                for c in v["corrections"]:
                    print(f"  - {c['message']}" + (f"\n    Drill: {c['drill']}" if c["drill"] else ""))
                if v["hidden_corrections"]:
                    print(f"  ({v['hidden_corrections']} more correction(s) and drills with Premium)")
            print(f"Report: {r['report']}")
        elif args.cmd == "weekly":
            print_weekly(args.name, t.weekly(args.name, args.week, args.shot, args.delivery))
        elif args.cmd == "monthly":
            trend = t.trend(args.name, args.weeks, args.end_week, args.shot, args.delivery)
            out = Path(args.out) if args.out else (BASE_DIR / "data" / "coaching" / "reports" / t.path.stem
                                                   / f"progress_{args.name}.html")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_progress(args.name, trend), encoding="utf-8")
            print(f"Progress report: {out}")
        elif args.cmd == "list":
            for r in t.list_clips(args.name):
                print(f"{r['id']:>4}  {r['date']}  {r['iso_week']}  {r['shot']:<18} {delivery_name(r['delivery']):<16} "
                      f"{'analysed' if r['analysable'] else 'not analysed':<12} score {r['overall_score']}  {Path(r['video_path']).name}")
    except (KeyError, ValueError, TierError, sqlite3.IntegrityError) as exc:
        raise SystemExit(str(exc).strip("'\"")) from None


if __name__ == "__main__":
    main()
