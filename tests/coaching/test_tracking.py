"""Tracking database, weekly summaries and the free/premium split, using synthetic analyses."""
import pytest

from coaching import report, rules
from coaching.tracking import TierError, Tracker, iso_week, render_progress, shift_week

SHOT = "forward_defensive"


def fake_analysis(metrics: dict, analysable: bool = True) -> dict:
    """The shape report.analyse() returns, built from metric values instead of a video."""
    scored = rules.evaluate(SHOT, metrics)
    span = {"start": 0, "end": 9, "start_s": 0.0, "end_s": 0.3}
    return {
        "generated": "2026-11-02T10:00:00", "video": "synthetic.mp4", "note": None, "batter": "right",
        "shot": {"chosen": SHOT, "name": scored["shot_name"], "source": "user", "hint": None},
        "analysable": analysable, "guard_overridden": False,
        "cant_analyse": [] if analysable else [{"code": "camera_moved", "reason": "The camera zoomed.", "tip": "Use a tripod."}],
        "overall_score": scored["overall_score"] if analysable else None,
        "checks_passed": scored["checks_passed"], "checks_measured": scored["checks_measured"],
        "checks": scored["checks"], "corrections": scored["corrections"] if analysable else [],
        "metrics": {k: {"value": v, "units": "torso lengths"} for k, v in metrics.items()}, "metrics_missing": {},
        "phases": {"events": {}, "phases": {k: span for k in report.PHASE_LABELS}, "notes": []},
        "data_quality": {"fps": 30.0, "frames": 60, "size": [1280, 720], "pose_model": "lite",
                         "pose_detected_fraction": 1.0, "gap_filled_fraction": 0.0, "torso_length_px": 200.0,
                         "facing_sign": 1, "frames_used": [0, 59], "camera_warnings": [], "warnings": [],
                         "landmark_file": "-"},
        "threshold_status": "PLACEHOLDER", "contact_image": None,
    }


GOOD = {"head_over_front_knee": 0.1, "head_vertical_movement": 0.1, "front_knee_angle": 130.0,
        "stride_length": 0.9, "finish_balance": 0.02, "front_elbow_height": 0.2, "head_total_movement": 0.3}
BAD = {**GOOD, "head_over_front_knee": -0.5, "stride_length": 0.3, "front_knee_angle": 175.0}


@pytest.fixture
def t(tmp_path, monkeypatch):
    monkeypatch.setattr("coaching.tracking.BASE_DIR", tmp_path)   # reports go to the temp folder
    return Tracker(tmp_path / "test.db")


def test_iso_weeks():
    assert iso_week("2026-11-02") == "2026-W45"
    assert shift_week("2026-W01", -1) == "2025-W52"


def test_clips_inherit_session_shot(t):
    t.add_user("asha", "premium")
    sid = t.start_session("asha", SHOT, "2026-11-02", delivery="bowler")
    r = t.add_clip("asha", "a.mp4", analysis=fake_analysis(GOOD))
    clip = t.list_clips("asha")[0]
    assert clip["shot"] == SHOT and clip["session_id"] == sid and clip["iso_week"] == "2026-W45"
    assert r["view"]["overall_score"] == 100


def test_weekly_summary_and_change(t):
    t.add_user("asha", "premium")
    t.start_session("asha", SHOT, "2026-10-27", delivery="bowler")                     # week 44
    t.add_clip("asha", "a.mp4", analysis=fake_analysis(BAD))
    t.start_session("asha", SHOT, "2026-11-02", delivery="bowler")                     # week 45
    t.add_clip("asha", "b.mp4", analysis=fake_analysis(GOOD))
    t.add_clip("asha", "c.mp4", analysis=fake_analysis(BAD))
    t.add_clip("asha", "d.mp4", analysis=fake_analysis(GOOD, analysable=False))   # excluded from averages
    [w] = t.weekly("asha", "2026-W45")
    cur = w["current"]
    assert (cur["clips"], cur["analysed"]) == (3, 2)
    assert cur["metrics"]["stride_length"] == pytest.approx((0.9 + 0.3) / 2)
    assert cur["pass_rate"]["head_over_knee"] == pytest.approx(0.5)
    assert w["previous"]["pass_rate"]["head_over_knee"] == pytest.approx(0.0)
    assert w["pass_rate_change"]["head_over_knee"] == pytest.approx(0.5)
    assert w["metric_change"]["stride_length"] == pytest.approx(0.6 - 0.3)


def test_monthly_trend_html(t):
    t.add_user("asha", "premium")
    for day, m in [("2026-10-13", BAD), ("2026-10-20", BAD), ("2026-11-02", GOOD)]:
        t.start_session("asha", SHOT, day, delivery="bowler")
        t.add_clip("asha", "x.mp4", analysis=fake_analysis(m))
    trend = t.trend("asha", weeks=5, end_week="2026-W45")
    weeks = trend[(SHOT, "bowler")]
    assert [w["week"] for w in weeks] == ["2026-W41", "2026-W42", "2026-W43", "2026-W44", "2026-W45"]
    assert weeks[3]["analysed"] == 0 and weeks[4]["score"] == 100
    page = render_progress("asha", trend)
    assert "<svg" in page and "2026-W45" in page and "Weekly table" in page


def test_free_user_weekly_clip_limit(t):
    t.add_user("ben", "free")
    t.start_session("ben", SHOT, "2026-11-02", delivery="bowler")
    for _ in range(5):
        t.add_clip("ben", "x.mp4", analysis=fake_analysis(GOOD))
    with pytest.raises(TierError):
        t.add_clip("ben", "x.mp4", analysis=fake_analysis(GOOD))
    t.start_session("ben", SHOT, "2026-11-09", delivery="bowler")                        # next week resets
    t.add_clip("ben", "x.mp4", analysis=fake_analysis(GOOD))


def test_unanalysable_clips_do_not_use_free_quota(t):
    t.add_user("ben", "free")
    t.start_session("ben", SHOT, "2026-11-02", delivery="bowler")
    for _ in range(6):
        t.add_clip("ben", "bad.mp4", analysis=fake_analysis(GOOD, analysable=False))
    t.add_clip("ben", "x.mp4", analysis=fake_analysis(GOOD))            # still allowed


def test_free_user_has_no_progress(t):
    t.add_user("ben", "free")
    t.start_session("ben", SHOT, "2026-11-02", delivery="bowler")
    with pytest.raises(TierError):
        t.weekly("ben")
    with pytest.raises(TierError):
        t.trend("ben")
    t.set_tier("ben", "premium")
    t.weekly("ben")


def test_free_view_shows_top_free_correction_only():
    a = fake_analysis(BAD)
    free, prem = report.view(a, "free"), report.view(a, "premium")
    tiers = {c["id"]: c["tier"] for c in rules.load()["shots"][SHOT]["checks"]}
    assert len(free["corrections"]) == 1 and tiers[free["corrections"][0]["id"]] == "free"
    assert free["corrections"][0]["drill"] is None and not free["show_details"] and not free["show_progress"]
    assert free["hidden_corrections"] == len(prem["corrections"]) - 1
    assert len(prem["corrections"]) == 3 and all(c["drill"] for c in prem["corrections"])
    assert free["overall_score"] == prem["overall_score"]


def test_cant_analyse_gives_no_corrections_in_any_tier():
    a = fake_analysis(BAD, analysable=False)
    for tier in ("free", "premium"):
        v = report.view(a, tier)
        assert v["corrections"] == [] and v["overall_score"] is None and v["cant_analyse"]
        page = report.render_html(a, v, None)
        assert "Couldn't analyse this clip" in page and "Use a tripod." in page


def test_session_needs_a_delivery_type(t):
    t.add_user("asha", "premium")
    with pytest.raises(ValueError):
        t.start_session("asha", SHOT, "2026-11-02", delivery="nets")
    sid = t.start_session("asha", SHOT, "2026-11-02", delivery="bowling_machine")
    t.add_clip("asha", "a.mp4", analysis=fake_analysis(GOOD))
    clip = t.list_clips("asha")[0]
    assert clip["delivery"] == "bowling_machine" and clip["session_id"] == sid


def test_weekly_and_trend_never_mix_delivery_types(t):
    t.add_user("asha", "premium")
    t.start_session("asha", SHOT, "2026-10-27", delivery="bowler")            # week 44, bowler
    t.add_clip("asha", "a.mp4", analysis=fake_analysis(GOOD))
    t.start_session("asha", SHOT, "2026-11-02", delivery="bowling_machine")   # week 45, machine
    t.add_clip("asha", "b.mp4", analysis=fake_analysis(BAD))
    rows = {r["delivery"]: r for r in t.weekly("asha", "2026-W45")}
    assert set(rows) == {"bowler", "bowling_machine"}
    machine = rows["bowling_machine"]
    assert machine["current"]["analysed"] == 1 and machine["previous"]["analysed"] == 0
    assert machine["score_change"] is None              # no machine clips last week, so no comparison
    assert rows["bowler"]["current"]["analysed"] == 0 and rows["bowler"]["previous"]["analysed"] == 1
    trend = t.trend("asha", weeks=2, end_week="2026-W45")
    assert set(trend) == {(SHOT, "bowler"), (SHOT, "bowling_machine")}
    assert [w["analysed"] for w in trend[(SHOT, "bowler")]] == [1, 0]
    assert "Bowling machine" in render_progress("asha", trend)
    assert [r["delivery"] for r in t.weekly("asha", "2026-W45", delivery="bowler")] == ["bowler"]


def test_old_database_gets_a_delivery_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:
        c.executescript("CREATE TABLE sessions (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, date TEXT NOT NULL, "
                        "shot TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')));"
                        "INSERT INTO sessions (user_id, date, shot) VALUES (1, '2026-10-01', 'forward_defensive');")
    Tracker(db)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT delivery FROM sessions").fetchone() == (None,)
        assert "delivery" in {r[1] for r in c.execute("PRAGMA table_info(clips)")}


def test_progress_sidebar_compares_one_delivery_type(t):
    from datetime import date
    from coachme.progress import progress
    t.add_user("asha", "premium")
    t.start_session("asha", SHOT, "2026-11-02", delivery="bowler")
    t.add_clip("asha", "a.mp4", analysis=fake_analysis(GOOD))
    t.start_session("asha", SHOT, "2026-11-03", delivery="throwdowns")
    t.add_clip("asha", "b.mp4", analysis=fake_analysis(BAD))
    p = progress(t, "asha", "week", today=date(2026, 11, 4))
    assert p["delivery"] == "throwdowns" and p["analysed"] == 1 and p["days"] == 2   # latest delivery by default
    assert [d["id"] for d in p["deliveries"]] == ["bowler", "throwdowns"]
    p = progress(t, "asha", "week", today=date(2026, 11, 4), delivery="bowler")
    assert p["analysed"] == 1 and p["score"] == 100


def test_inactive_shots_are_hidden_until_approved():
    active, every = rules.shots(), rules.all_shots()
    assert set(active) == {"forward_defensive", "front_foot_drive"}
    assert {"pull", "hook", "square_cut", "late_cut", "lofted", "down_the_wicket", "flick"} <= set(every)
    for s in set(every) - set(active):
        spec = rules.load()["shots"][s]
        assert spec["active"] is False and spec["checks"]


def test_tier_split_reads_rules_yaml(monkeypatch):
    r = rules.load()
    patched = {**r, "tiers": {**r["tiers"], "free": {**r["tiers"]["free"], "max_corrections": 2, "drills": True}}}
    monkeypatch.setattr(rules, "load", lambda *a, **k: patched)
    v = report.view(fake_analysis({**BAD, "head_vertical_movement": 0.9}), "free")
    assert len(v["corrections"]) == 2 and all(c["drill"] for c in v["corrections"])


def test_session_camera_mode_comes_from_the_shot(t):
    import sqlite3
    t.add_user("asha")
    sid = t.start_session("asha", "front_foot_drive", "2026-11-02", delivery="bowler")
    with sqlite3.connect(t.path) as c:
        assert c.execute("SELECT camera_mode FROM sessions WHERE id = ?", (sid,)).fetchone() == ("side_on",)
    modes = {s: rules.camera_mode(s) for s in rules.all_shots()}
    assert {s for s, m in modes.items() if m == "front_on"} == {"pull", "hook", "square_cut", "late_cut"}
    assert {s for s, m in modes.items() if m == "side_on"} == {"forward_defensive", "front_foot_drive", "flick",
                                                               "lofted", "down_the_wicket"}


def test_old_database_gets_camera_mode_from_its_shots(tmp_path):
    import sqlite3
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:
        c.executescript("CREATE TABLE sessions (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, date TEXT NOT NULL, "
                        "shot TEXT NOT NULL, delivery TEXT, created_at TEXT NOT NULL DEFAULT (datetime('now')));"
                        "INSERT INTO sessions (user_id, date, shot) VALUES (1, '2026-10-01', 'front_foot_drive');")
    Tracker(db)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT camera_mode FROM sessions").fetchone() == ("side_on",)


def test_front_on_shots_cannot_be_activated_yet(monkeypatch, tmp_path):
    import yaml
    r = yaml.safe_load(rules.RULES_PATH.read_text(encoding="utf-8"))
    r["shots"]["pull"]["active"] = True
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump(r, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="camera mode 'front_on' has no metrics yet"):
        rules.load(p)


def test_coachme_shows_the_filming_tip_for_the_shots_camera_mode(t):
    from coachme.chat import Chat, filming
    side, front = filming("side_on"), filming("front_on")
    assert "side-on" in side["upload_text"].lower() and side["link"]["href"] == "/protocol"
    assert "behind the bowler" in front["tip"].lower() and front["link"]["href"] == "/protocol/front_on"
    assert filming(None) == side                                   # sessions from before camera modes
    t.add_user("asha")
    sid = t.start_session("asha", "front_foot_drive", "2026-11-02", delivery="bowler")
    chat = Chat(t)
    chat.start(sid, "front_foot_drive", "bowler")
    upload = [m for m in chat.messages(sid, "free") if m["kind"] == "upload"][-1]["data"]
    assert upload["camera"] == "Side-on" and upload["tip"] == side["tip"]
