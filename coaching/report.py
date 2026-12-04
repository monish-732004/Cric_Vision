"""One video -> pose -> phases -> guard -> metrics -> rules -> JSON + HTML report.

Usage:
    py -3 -m coaching.report VIDEO --shot forward_defensive|front_foot_drive
                             [--batter right|left] [--tier free|premium] [--out-dir DIR]
                             [--pose-model lite|full|heavy] [--note TEXT] [--no-hint]

The shot is always the user's choice (in the app it is picked once per session and inherited by
every clip). The frozen classifier only adds a "did you mean…?" hint and a top-2 one-tap list;
it never changes the shot.

If the clip fails the "can't analyse" guard (coaching/guard.py), the report gives no corrections,
only the reasons and re-filming tips. --ignore-guard exists for layout review of demo footage only.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from coaching import BASE_DIR, guard as guard_mod, metrics as metrics_mod, phases as phases_mod
from coaching import pose as pose_mod, rules as rules_mod
from coaching.pose import NOSE, sides
from coaching.tracking import DELIVERIES, delivery_name

sys.path.insert(0, str(BASE_DIR))
from src.coaching.overlay_renderer import BODY_CONNECTIONS  # noqa: E402

REPORT_DIR = BASE_DIR / "data" / "coaching" / "reports"


# ── Classifier hint (never overrides the user's shot) ──────────────────────────────

def shot_hint(video: Path, shot: str) -> dict | None:
    from coaching.shot_classifier import predict_shot
    rules = rules_mod.load()
    tag = predict_shot(video)
    active = set(rules_mod.shots())
    mapping = {cls: s for cls, s in rules["classifier"]["class_to_shot"].items() if s in active}
    thr = rules["classifier"]["confidence_threshold"]
    one_tap = []
    for cls, p in tag["top2"]:
        s = mapping.get(cls)
        if s and s not in one_tap:
            one_tap.append(s)
    mapped = mapping.get(tag["shot"])
    did_you_mean = mapped if mapped and mapped != shot and tag["confidence"] >= thr else None
    return {"classifier": tag, "threshold": thr, "one_tap": one_tap, "did_you_mean": did_you_mean}


# ── Contact frame image ──────────────────────────────────────────────────────────────

def contact_image(video: Path, pose, frame_idx: int, batter: str) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx + pose.offset)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    p = pose.pixels[frame_idx]
    front, _ = sides(batter)
    t = max(2, round(img.shape[0] / 300))

    def pt(j):
        return (int(round(p[j, 0])), int(round(p[j, 1]))) if np.isfinite(p[j]).all() else None

    for a, b in BODY_CONNECTIONS:
        if pt(a) and pt(b):
            cv2.line(img, pt(a), pt(b), (230, 230, 230), t, cv2.LINE_AA)
    key = {NOSE: "head", front.knee: "front knee", front.elbow: "front elbow",
           front.wrist: "front wrist", front.ankle: "front ankle"}
    for j, name in key.items():
        if pt(j):
            cv2.circle(img, pt(j), 3 * t, (0, 200, 255), -1, cv2.LINE_AA)
            cv2.putText(img, name, (pt(j)[0] + 4 * t, pt(j)[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * t, (0, 200, 255), max(1, t // 2), cv2.LINE_AA)
    if pt(NOSE):   # vertical line from the head, to show head-over-knee
        cv2.line(img, pt(NOSE), (pt(NOSE)[0], img.shape[0] - 1), (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"contact (frame {frame_idx + pose.offset})", (10, 12 * t), cv2.FONT_HERSHEY_SIMPLEX,
                0.45 * t, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)
    return img


def skeleton_preview(video: Path, pose, out_path: Path, batter: str, width: int = 480, speed: float = 0.5) -> Path | None:
    """Looping animated WebP of the analysed frames with the skeleton drawn on, at `speed` x real time."""
    from PIL import Image
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, pose.offset)
    front, _ = sides(batter)
    frames = []
    for i in range(pose.n):
        ok, img = cap.read()
        if not ok:
            break
        p = pose.pixels[i]
        t = max(2, round(img.shape[0] / 300))
        for a, b in BODY_CONNECTIONS:
            if np.isfinite(p[[a, b]]).all():
                cv2.line(img, tuple(int(v) for v in np.round(p[a])), tuple(int(v) for v in np.round(p[b])),
                         (230, 230, 230), t, cv2.LINE_AA)
        for j in (NOSE, front.knee, front.elbow, front.wrist, front.ankle):
            if np.isfinite(p[j]).all():
                cv2.circle(img, tuple(int(v) for v in np.round(p[j])), 3 * t, (0, 200, 255), -1, cv2.LINE_AA)
        h = round(img.shape[0] * width / img.shape[1])
        small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        return None
    frames[0].save(out_path, format="WEBP", save_all=True, append_images=frames[1:], loop=0,
                   duration=round(1000 / (pose.fps * speed)), quality=70, method=4)
    return out_path


# ── Analysis ─────────────────────────────────────────────────────────────────────────

def analyse(video: str | Path, shot: str, batter: str = "right", out_dir: str | Path | None = None,
            note: str | None = None, hint: bool = True, model: str | None = None,
            ignore_guard: bool = False, progress=None, preview: bool = False, delivery: str | None = None) -> dict:
    """Full analysis for one clip. The result holds everything; view() decides what a tier sees.

    progress: optional callback(stage) with stage in pose | contact | checks | report.
    preview: also write a looping skeleton-overlay preview (preview.webp).
    """
    step = progress or (lambda stage: None)
    video = Path(video)
    if shot not in rules_mod.shots():
        raise ValueError(f"shot must be one of {rules_mod.shots()}")
    out = Path(out_dir) if out_dir else REPORT_DIR / video.stem
    out.mkdir(parents=True, exist_ok=True)

    step("pose")
    pose = pose_mod.load(video, batter, model)
    step("contact")
    ph = phases_mod.detect(pose, batter)
    step("checks")
    problems = guard_mod.check(pose, ph)
    analysable = not problems or ignore_guard
    values, missing = metrics_mod.compute(pose, ph, batter)
    scored = rules_mod.evaluate(shot, values)

    step("report")
    img = contact_image(video, pose, ph.events["contact"], batter)
    img_path = out / "contact.png"
    if img is not None:
        cv2.imwrite(str(img_path), img)
    preview_path = skeleton_preview(video, pose, out / "preview.webp", batter) if preview else None

    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "video": str(video.resolve()), "note": note, "batter": batter, "delivery": delivery,
        "shot": {"chosen": shot, "name": scored["shot_name"], "source": "user",
                 "hint": shot_hint(video, shot) if hint else None},
        "analysable": analysable, "guard_overridden": bool(problems) and ignore_guard,
        "cant_analyse": problems,
        "overall_score": scored["overall_score"] if analysable else None,
        "checks_passed": scored["checks_passed"], "checks_measured": scored["checks_measured"],
        "checks": scored["checks"], "corrections": scored["corrections"] if analysable else [],
        "metrics": {k: {"value": v, "units": metrics_mod.UNITS[k]} for k, v in values.items()},
        "metrics_missing": missing,
        "phases": ph.to_dict(pose.fps, pose.offset),
        "data_quality": {"fps": pose.fps, "frames": len(pose.raw), "size": [pose.width, pose.height],
                         "pose_model": pose.meta.get("model"),
                         "pose_detected_fraction": round(pose.meta["detected_fraction"], 3),
                         "gap_filled_fraction": round(pose.meta["filled_fraction"], 3),
                         "torso_length_px": round(pose.torso_px, 1), "facing_sign": pose.forward_sign,
                         "frames_used": [pose.offset, pose.offset + pose.n - 1],
                         "camera_warnings": pose.meta["camera_warnings"], "warnings": pose.warnings + ph.notes,
                         "landmark_file": pose.meta["landmark_file"]},
        "threshold_status": scored["threshold_status"],
        "contact_image": str(img_path) if img is not None else None,
        "preview_image": str(preview_path) if preview_path else None,
        "out_dir": str(out),
    }


def view(analysis: dict, tier: str) -> dict:
    """What a user on `tier` is shown, following rules.yaml -> tiers."""
    rules = rules_mod.load()
    cfg = rules["tiers"][tier]
    corrections = analysis["corrections"]
    if tier == "free":
        corrections = [c for c in corrections if c["tier"] == "free"]
    hidden = len(analysis["corrections"]) - len(corrections)
    limit = cfg["max_corrections"]
    shown = corrections[:limit] if limit else corrections
    hidden += len(corrections) - len(shown)
    return {
        "tier": tier,
        "shot": analysis["shot"]["name"],
        "delivery": analysis.get("delivery"),
        "analysable": analysis["analysable"],
        "cant_analyse": analysis["cant_analyse"],
        "overall_score": analysis["overall_score"],
        "corrections": [{"id": c["id"], "label": c.get("label", c["id"]), "message": c["message"],
                         "drill": c["drill"] if cfg["drills"] else None} for c in shown],
        "hidden_corrections": hidden if analysis["analysable"] else 0,
        "show_details": "metrics" in cfg["show"],
        "show_progress": cfg["progress"],
    }


def write(analysis: dict, tier: str = "premium") -> dict:
    """Write report.json (full analysis + the tier's view) and report.html (the tier's view)."""
    out = Path(analysis["out_dir"])
    v = view(analysis, tier)
    img = cv2.imread(analysis["contact_image"]) if analysis["contact_image"] else None
    (out / "report.json").write_text(json.dumps({**analysis, "view": v}, indent=2, default=float), encoding="utf-8")
    (out / "report.html").write_text(render_html(analysis, v, img), encoding="utf-8")
    return v


def run(video, shot, batter="right", out_dir=None, note=None, tier="premium", hint=True, model=None,
        ignore_guard=False, delivery=None) -> dict:
    a = analyse(video, shot, batter, out_dir, note, hint, model, ignore_guard, delivery=delivery)
    a["view"] = write(a, tier)
    return a


# ── HTML ─────────────────────────────────────────────────────────────────────────────

def _fmt(v, units=""):
    if v is None:
        return "—"
    if units == "degrees":
        return f"{v:.0f}°"
    return f"{v:+.2f}"


def _range(r, units):
    lo, hi = r
    u = "°" if units == "degrees" else ""
    if lo is None:
        return f"≤ {hi:g}{u}"
    if hi is None:
        return f"≥ {lo:g}{u}"
    return f"{lo:g}{u} to {hi:g}{u}"


PHASE_LABELS = {"stance": "Stance", "backlift": "Backlift", "stride": "Stride", "contact": "Downswing to contact",
                "follow_through": "Follow-through"}

CSS = """
/* Layout: one reading column; summary (score + corrections + contact frame) first, detail tables after. */
:root {
  --bg: #f4f6f3; --surface: #ffffff; --ink: #1b221d; --muted: #5d6a61; --line: #dbe2dc;
  --accent: #2c6e49; --accent-soft: #e2efe6; --pass: #1f7a4d; --fail: #b3261e; --na: #8a6500;
  --warn-bg: #fbf1d9; --warn-ink: #5c4300; --info-bg: #e8eef4; --info-ink: #24384d;
  --p1: #b9cbbf; --p2: #8fb39c; --p3: #5f9677; --p4: #2c6e49; --p5: #c9d6cd;
  --font-display: "Barlow Semi Condensed", "Arial Narrow", system-ui, sans-serif;
  --font-body: "Source Sans 3", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-data: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121614; --surface: #1a201c; --ink: #e5ebe6; --muted: #9aa89f; --line: #2c3530;
  --accent: #6fc196; --accent-soft: #1f3328; --pass: #6fc196; --fail: #ff8f86; --na: #e3c063;
  --warn-bg: #33291a; --warn-ink: #f0d9a2; --info-bg: #1c2733; --info-ink: #c5d6e8;
  --p1: #2d3a32; --p2: #3c5747; --p3: #4f7a61; --p4: #6fc196; --p5: #26302a; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #121614; --surface: #1a201c; --ink: #e5ebe6; --muted: #9aa89f; --line: #2c3530;
  --accent: #6fc196; --accent-soft: #1f3328; --pass: #6fc196; --fail: #ff8f86; --na: #e3c063;
  --warn-bg: #33291a; --warn-ink: #f0d9a2; --info-bg: #1c2733; --info-ink: #c5d6e8;
  --p1: #2d3a32; --p2: #3c5747; --p3: #4f7a61; --p4: #6fc196; --p5: #26302a; color-scheme: dark; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.55 var(--font-body); }
main { max-width: 980px; margin: 0 auto; display: grid; gap: 20px;
  padding-block: 28px 56px; padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1, h2 { font-family: var(--font-display); font-weight: 600; text-wrap: balance; margin: 0; }
h1 { font-size: 2rem; letter-spacing: .01em; } h2 { font-size: 1.2rem; }
.eyebrow { font: 600 .75rem/1 var(--font-body); letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.meta { color: var(--muted); font-size: .9rem; }
.head { display: grid; gap: 6px; }
.notes { display: grid; gap: 8px; }
.note { border-radius: 8px; padding: 10px 14px; font-size: .92rem; }
.note.info { background: var(--info-bg); color: var(--info-ink); }
.note.warn { background: var(--warn-bg); color: var(--warn-ink); }
.summary { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr); gap: 20px; align-items: start; }
@media (max-width: 760px) { .summary { grid-template-columns: 1fr; } }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 18px; display: grid; gap: 14px; min-width: 0; }
.score { display: flex; align-items: baseline; gap: 10px; }
.score b { font: 600 3.4rem/1 var(--font-display); color: var(--accent); font-variant-numeric: tabular-nums; }
.score span { color: var(--muted); }
.corr { margin: 0; padding: 0; list-style: none; display: grid; gap: 12px; }
.corr li { display: grid; gap: 4px; padding-left: 12px; border-left: 3px solid var(--fail); }
.corr .drill { color: var(--muted); font-size: .92rem; }
.locked { color: var(--muted); font-size: .9rem; background: var(--accent-soft); border-radius: 6px; padding: 8px 12px; }
.cant { border-left: 4px solid var(--na); }
.cant ul { margin: 0; padding-left: 18px; display: grid; gap: 10px; }
.cant .tip { color: var(--muted); }
figure { margin: 0; display: grid; gap: 6px; } figure img { width: 100%; height: auto; border-radius: 6px; display: block; }
figcaption { color: var(--muted); font-size: .85rem; }
.strip { display: flex; height: 30px; border-radius: 6px; overflow: hidden; position: relative; }
.strip div { display: flex; align-items: center; justify-content: center; min-width: 0; overflow: hidden;
  font: 600 .7rem/1 var(--font-body); letter-spacing: .04em; text-transform: uppercase; color: var(--ink); white-space: nowrap; }
.strip .s0 { background: var(--p1); } .strip .s1 { background: var(--p2); } .strip .s2 { background: var(--p3); }
.strip .s3 { background: var(--p4); color: var(--surface); } .strip .s4 { background: var(--p5); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: .85rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: .93rem; }
th { text-align: left; font: 600 .75rem/1.2 var(--font-body); letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
td.num { font-family: var(--font-data); font-size: .88rem; font-variant-numeric: tabular-nums; white-space: nowrap; }
.st { font: 600 .72rem/1 var(--font-body); letter-spacing: .06em; padding: 3px 7px; border-radius: 4px; border: 1px solid currentColor; }
.st.pass { color: var(--pass); } .st.fail { color: var(--fail); } .st.not_measured { color: var(--na); }
.tier { font-size: .75rem; color: var(--muted); }
.hint { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: .9rem; }
.chip { border: 1px solid var(--line); border-radius: 999px; padding: 3px 10px; background: var(--surface); }
.dq { color: var(--muted); font-size: .88rem; }
"""


def render_html(a: dict, v: dict, img: np.ndarray | None) -> str:
    e = html.escape
    units = {k: m["units"] for k, m in a["metrics"].items()}
    tier_premium = v["show_details"]

    notes = []
    if a.get("note"):
        notes.append(f'<div class="note warn">{e(a["note"])}</div>')
    if a.get("guard_overridden"):
        notes.append('<div class="note warn">Guard overridden for layout review: this clip failed the '
                     '"can\'t analyse" checks below, so these corrections must not be shown to a player.</div>')
    notes.append(f'<div class="note info">Every pass/fail threshold, drill and metric definition is a '
                 f'{e(a["threshold_status"])} or coach-confirmed definition. Not coaching advice yet.</div>')

    hint_html = ""
    h = a["shot"].get("hint")
    if h:
        tag = h["classifier"]
        parts = [f'<span class="meta">Classifier hint: {e(tag["shot"])} {tag["confidence"]:.0%}</span>']
        if h["did_you_mean"]:
            parts.append(f'<span class="chip">Did you mean {e(rules_mod.load()["shots"][h["did_you_mean"]]["name"])}?</span>')
        for s in h["one_tap"]:
            parts.append(f'<span class="chip">{e(rules_mod.load()["shots"][s]["name"])}</span>')
        hint_html = f'<div class="hint">{"".join(parts)}</div>'

    # Summary panel
    if not v["analysable"]:
        items = "".join(f'<li><strong>{e(p["reason"])}</strong><div class="tip">Re-filming tip: {e(p["tip"])}</div></li>'
                        for p in v["cant_analyse"])
        summary = (f'<section class="panel cant"><span class="eyebrow">Result</span><h2>Couldn\'t analyse this clip</h2>'
                   f'<p class="meta">No corrections are given for this clip. Please re-film following the protocol.</p>'
                   f'<ul>{items}</ul></section>')
    else:
        corr = "".join(
            f'<li><strong>{e(c["message"])}</strong>'
            + (f'<span class="drill">Drill: {e(c["drill"])}</span>' if c["drill"] else "") + "</li>"
            for c in v["corrections"]) or "<li><strong>Every measured check passed.</strong></li>"
        locked = (f'<div class="locked">{v["hidden_corrections"]} more correction(s) and drills with Premium.</div>'
                  if v["hidden_corrections"] else "")
        score = "—" if v["overall_score"] is None else v["overall_score"]
        summary = (f'<section class="panel"><span class="eyebrow">Overall score</span>'
                   f'<div class="score"><b>{score}</b><span>/ 100 · {a["checks_passed"]} of {a["checks_measured"]} checks passed</span></div>'
                   f'<h2>{"Top correction" if len(v["corrections"]) == 1 else "Most important corrections"}</h2>'
                   f'<ul class="corr">{corr}</ul>{locked}</section>')
    fig = ""
    if img is not None and (v["analysable"] or tier_premium):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        fig = (f'<section class="panel"><figure><img alt="Contact frame with the head, front knee, elbow, wrist and '
               f'ankle marked" src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}">'
               f'<figcaption>Detected contact frame. The vertical line drops from the head to show head over front knee.'
               f'</figcaption></figure></section>')

    details = ""
    if tier_premium:
        ph = a["phases"]["phases"]
        total = max(1, ph["follow_through"]["end"] - ph["stance"]["start"] + 1)
        strip = "".join(
            f'<div class="s{i}" style="flex:{max(1, p["end"] - p["start"] + 1)}" title="{e(PHASE_LABELS[k])}">'
            f'{e(PHASE_LABELS[k]) if (p["end"] - p["start"] + 1) / total > 0.14 else ""}</div>'
            for i, (k, p) in enumerate(ph.items()))
        legend = "".join(f'<span>{e(PHASE_LABELS[k])}: frames {p["start"]}–{p["end"]} '
                         f'({p["start_s"]:.2f}–{p["end_s"]:.2f} s)</span>' for k, p in ph.items())
        rows = "".join(
            f'<tr><td>{e(c["id"].replace("_", " "))}<div class="tier">{e(c["tier"])}</div></td>'
            f'<td class="num">{_fmt(c["value"], units[c["metric"]])}</td>'
            f'<td class="num">{_range(c["good_range"], units[c["metric"]])}</td>'
            f'<td><span class="st {c["status"]}">{e(c["status"].replace("_", " ").upper())}</span></td></tr>'
            for c in a["checks"])
        mrows = "".join(
            f'<tr><td>{e(k.replace("_", " "))}</td><td class="num">{_fmt(m["value"], m["units"])}</td>'
            f'<td>{e(m["units"])}</td><td class="meta">{e(a["metrics_missing"].get(k, ""))}</td></tr>'
            for k, m in a["metrics"].items())
        details = (f'<section class="panel"><span class="eyebrow">Phases</span><div class="strip">{strip}</div>'
                   f'<div class="legend">{legend}</div></section>'
                   f'<section class="panel"><span class="eyebrow">Checks</span><div class="scroll"><table>'
                   f'<tr><th>Check</th><th>Value</th><th>Placeholder range</th><th>Result</th></tr>{rows}</table></div></section>'
                   f'<section class="panel"><span class="eyebrow">Measurements</span><div class="scroll"><table>'
                   f'<tr><th>Metric</th><th>Value</th><th>Units</th><th>Note</th></tr>{mrows}</table></div></section>')

    dq = a["data_quality"]
    warn = "".join(f'<div class="note warn">{e(w)}</div>' for w in dq["warnings"])
    dq_html = (f'<section class="panel"><span class="eyebrow">Clip quality</span>{warn}<div class="dq">'
               f'{dq["frames"]} frames at {dq["fps"]:.0f} fps, {dq["size"][0]}×{dq["size"][1]} · pose model {e(str(dq["pose_model"]))} · '
               f'pose found in {dq["pose_detected_fraction"]:.0%} of frames · frames analysed {dq["frames_used"][0]}–{dq["frames_used"][1]} · '
               f'{dq["gap_filled_fraction"]:.1%} of landmark values gap-filled · torso {dq["torso_length_px"]:.0f} px</div></section>')

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>{e(a["shot"]["name"])} Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@600&family=IBM+Plex+Mono:wght@400&family=Source+Sans+3:wght@400;600&display=swap">
<style>{CSS}</style></head><body><main>
<header class="head"><span class="eyebrow">CricVision · {e(v["tier"])} view</span><h1>{e(a["shot"]["name"])}</h1>
<div class="meta">{e(Path(a["video"]).name)} · {e(a["generated"][:16].replace("T", " "))} · {e(a["batter"])}-handed batter · shot chosen by you · {e(delivery_name(a.get("delivery")))}</div>
{hint_html}</header>
<div class="notes">{"".join(notes)}</div>
<div class="summary">{summary}{fig}</div>
{details}
{dq_html}
</main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--shot", required=True, choices=rules_mod.shots())
    ap.add_argument("--batter", choices=["right", "left"], default="right")
    ap.add_argument("--tier", choices=["free", "premium"], default="premium")
    ap.add_argument("--delivery", choices=list(DELIVERIES),
                    help="What the batter faced; shown on the report")
    ap.add_argument("--out-dir")
    ap.add_argument("--pose-model", choices=["lite", "full", "heavy"], help="Default from coaching/settings.yaml")
    ap.add_argument("--note", help="Banner text shown at the top of the report")
    ap.add_argument("--no-hint", action="store_true", help="Skip the classifier's did-you-mean hint")
    ap.add_argument("--ignore-guard", action="store_true", help="Layout review only: show corrections even "
                    "when the clip fails the can't-analyse guard (the report says so)")
    args = ap.parse_args()
    a = run(args.video, args.shot, args.batter, args.out_dir, args.note, args.tier, not args.no_hint,
            args.pose_model, args.ignore_guard, args.delivery)
    v = a["view"]
    if not v["analysable"]:
        print(f"{v['shot']}: couldn't analyse this clip")
        for p in v["cant_analyse"]:
            print(f"  - {p['reason']}\n    Tip: {p['tip']}")
    else:
        print(f"{v['shot']}: score {v['overall_score']} ({a['checks_passed']}/{a['checks_measured']} checks passed)"
              + ("  [guard overridden]" if a["guard_overridden"] else ""))
        for c in v["corrections"]:
            print(f"  - {c['message']}" + (f"\n    Drill: {c['drill']}" if c["drill"] else ""))
        if v["hidden_corrections"]:
            print(f"  ({v['hidden_corrections']} more with Premium)")
    h = a["shot"]["hint"]
    if h and h["did_you_mean"]:
        print(f"  Hint: did you mean {h['did_you_mean']}?")
    print(f"Report: {Path(a['out_dir']) / 'report.html'}")


if __name__ == "__main__":
    main()
