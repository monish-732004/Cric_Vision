"""CoachMe FastAPI backend. Local only: no cloud services, no LLM API.

Start:  py -3 -m coachme [--port 8000] [--db data/cricvision.db]
"""
from __future__ import annotations

import argparse
import re
import shutil
import socket
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from coaching import BASE_DIR, rules as rules_mod
from coaching.tracking import DELIVERIES, TierError, Tracker, delivery_name, iso_week
from coachme import progress as progress_mod
from coachme.chat import Chat, delivery_from_text, shot_from_text, shot_name

STATIC = Path(__file__).resolve().parent / "static"
UPLOADS = BASE_DIR / "data" / "coachme" / "uploads"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp"}
PLAYER = "Player"
STAGES = {"queued": "Getting your clip ready…", "pose": "Detecting pose…", "contact": "Finding contact…",
          "checks": "Checking the clip…", "report": "Building your report…"}


def create_app(db_path: str | Path | None = None) -> FastAPI:
    tracker = Tracker(db_path)
    chat = Chat(tracker)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    try:
        tracker.user(PLAYER)
    except KeyError:
        tracker.add_user(PLAYER, "free")
    jobs: dict[str, dict] = {}
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=1)    # one analysis at a time; pose + CNN are CPU-heavy

    app = FastAPI(title="CoachMe")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def me() -> dict:
        u = tracker.user(PLAYER)
        tier = rules_mod.load()["tiers"][u["tier"]]
        week = iso_week(date.today())
        return {"name": u["name"], "tier": u["tier"], "batter": u["batter"],
                "ignore_guard": chat.setting("ignore_guard", "0") == "1",
                "clips_this_week": tracker.clips_this_week(u["id"], week),
                "limit": tier["max_clips_per_week"]}

    def session_row(sid: int) -> sqlite3.Row:
        u = tracker.user(PLAYER)
        with closing(sqlite3.connect(tracker.path)) as c:
            c.row_factory = sqlite3.Row
            row = c.execute("SELECT * FROM sessions WHERE id = ? AND user_id = ?", (sid, u["id"])).fetchone()
        if row is None:
            raise HTTPException(404, "Session not found")
        return row

    def session_info(s: sqlite3.Row) -> dict:
        with closing(sqlite3.connect(tracker.path)) as c:
            c.row_factory = sqlite3.Row
            clips = c.execute("SELECT c.*, (SELECT COUNT(*) FROM check_results r WHERE r.clip_id = c.id AND r.status = 'pass') AS passed, "
                              "(SELECT COUNT(*) FROM check_results r WHERE r.clip_id = c.id AND r.status != 'not_measured') AS measured "
                              "FROM clips c WHERE c.session_id = ? ORDER BY c.id", (s["id"],)).fetchall()
            first = c.execute("SELECT MIN(created_at) FROM messages WHERE session_id = ?", (s["id"],)).fetchone()[0]
        last_ok = next((r for r in reversed(clips) if r["analysable"]), None)
        if last_ok is not None:
            summary = f"{last_ok['passed']}/{last_ok['measured']} checks"
        elif clips:
            summary = "Couldn't analyse"
        else:
            summary = "No clips yet"
        return {"id": s["id"], "shot": s["shot"], "shot_name": shot_name(s["shot"]), "date": s["date"],
                "delivery": s["delivery"], "delivery_name": delivery_name(s["delivery"]),
                "camera_mode": s["camera_mode"] or "side_on",
                "camera_name": rules_mod.camera_spec(s["camera_mode"])["name"],
                "created_at": first or s["created_at"], "clips": len(clips), "summary": summary}

    # ── pages ─────────────────────────────────────────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/protocol", response_class=HTMLResponse)
    def protocol():
        md = (BASE_DIR / "docs" / "filming_protocol.md").read_text(encoding="utf-8")
        return HTMLResponse(protocol_page(md))

    @app.get("/protocol/front_on", response_class=HTMLResponse)
    def protocol_front_on():
        """The front-on filming protocol section of docs/camera_modes.md (pull, hook and cuts; not live yet)."""
        md = (BASE_DIR / "docs" / "camera_modes.md").read_text(encoding="utf-8")
        start = md.index("## Front-on filming protocol")
        nxt = md.find("\n## ", start + 3)
        return HTMLResponse(protocol_page(md[start:nxt if nxt != -1 else None]))

    # ── user and settings ─────────────────────────────────────────────────────────
    @app.get("/api/me")
    def get_me():
        return me()

    @app.post("/api/settings")
    async def settings(req: Request):
        body = await req.json()
        if "tier" in body:
            if body["tier"] not in ("free", "premium"):
                raise HTTPException(400, "tier must be free or premium")
            tracker.set_tier(PLAYER, body["tier"])
        if "ignore_guard" in body:
            chat.set_setting("ignore_guard", "1" if body["ignore_guard"] else "0")
        return me()

    # ── sessions and messages ─────────────────────────────────────────────────────
    @app.get("/api/sessions")
    def sessions():
        u = tracker.user(PLAYER)
        with closing(sqlite3.connect(tracker.path)) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM sessions WHERE user_id = ? ORDER BY id DESC", (u["id"],)).fetchall()
        return [session_info(r) for r in rows]

    @app.post("/api/sessions")
    async def new_session(req: Request):
        body = await req.json()
        text = (body.get("text") or "").strip()
        shot = body.get("shot") or shot_from_text(text)
        if shot not in rules_mod.shots():
            names = [shot_name(s) for s in rules_mod.shots()]
            return JSONResponse({"session": None, "reply": {
                "role": "bot", "kind": "text", "data": {
                    "text": f"For now I can coach a {' or a '.join(n.lower() for n in names)}. "
                            "Which one are you working on?", "chips": names}}})
        delivery = body.get("delivery") or delivery_from_text(text)
        if delivery not in DELIVERIES:
            return JSONResponse({"session": None, "shot": shot, "reply": {
                "role": "bot", "kind": "text", "data": {
                    "text": f"{shot_name(shot)}. What are you facing today? I only compare your progress with "
                            "sessions against the same kind of delivery, because technique changes between them.",
                    "chips": list(DELIVERIES.values())}}})
        sid = tracker.start_session(PLAYER, shot, date.today().isoformat(), delivery=delivery)
        chat.start(sid, shot, delivery)
        return {"session": session_info(session_row(sid)), "messages": chat.messages(sid, me()["tier"])}

    @app.get("/api/sessions/{sid}")
    def get_session(sid: int):
        return {"session": session_info(session_row(sid)), "messages": chat.messages(sid, me()["tier"])}

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: int):
        session_row(sid)
        thumbs = _thumbs_for_session(tracker, sid)
        tracker.delete_session(sid, UPLOADS)
        chat.delete_session_messages(sid)
        for t in thumbs:
            t.unlink(missing_ok=True)
        return {"ok": True}

    @app.post("/api/sessions/{sid}/messages")
    async def say(sid: int, req: Request):
        session_row(sid)
        body = await req.json()
        text = (body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "empty message")
        last = _last_message_id(chat, sid)
        chat.reply(sid, PLAYER, text)
        return {"messages": chat.messages(sid, me()["tier"], after_id=last)}

    # ── clips ─────────────────────────────────────────────────────────────────────
    @app.post("/api/sessions/{sid}/clips")
    async def upload(sid: int, file: UploadFile = File(...)):
        s = session_row(sid)
        ext = Path(file.filename or "").suffix.lower()
        if ext not in VIDEO_EXT:
            raise HTTPException(400, f"That doesn't look like a video ({ext or 'no extension'}). "
                                     "Upload an MP4 or MOV from your phone.")
        info = me()
        last = _last_message_id(chat, sid)
        if info["limit"] is not None and info["clips_this_week"] >= info["limit"]:
            chat.limit_reached(sid, info["clips_this_week"], info["limit"])
            return {"job": None, "messages": chat.messages(sid, info["tier"], after_id=last)}

        stem = uuid.uuid4().hex[:12]
        video = UPLOADS / f"{stem}{ext}"
        with open(video, "wb") as f:
            shutil.copyfileobj(file.file, f)
        thumb = UPLOADS / f"{stem}.jpg"
        _thumbnail(video, thumb)
        msg_id = chat.add(sid, "user", "clip", {"thumb": f"/media/thumb/{stem}", "name": file.filename})

        job_id = uuid.uuid4().hex
        jobs[job_id] = {"status": "queued", "stage": STAGES["queued"], "session": sid, "last": last}

        def run():
            def step(stage):
                with lock:
                    jobs[job_id].update(status="running", stage=STAGES.get(stage, stage))
            try:
                r = tracker.add_clip(PLAYER, video, session_id=sid, day=date.today().isoformat(), progress=step,
                                     ignore_guard=chat.setting("ignore_guard", "0") == "1", preview=True)
                chat.set_clip(msg_id, r["clip_id"])
                chat.add(sid, "bot", "result" if r["analysis"]["analysable"] else "cant", clip_id=r["clip_id"])
            except TierError:
                u = me()
                chat.limit_reached(sid, u["clips_this_week"], u["limit"])
            except Exception as exc:   # unreadable video, too few frames, etc.
                chat.error(sid, str(exc).split("\n")[0][:160])
            with lock:
                jobs[job_id].update(status="done", stage="")

        pool.submit(run)
        return {"job": job_id, "messages": chat.messages(sid, info["tier"], after_id=last)}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = jobs.get(job_id)
        if j is None:
            raise HTTPException(404, "unknown job")
        out = {"status": j["status"], "stage": j["stage"]}
        if j["status"] == "done":
            out["messages"] = chat.messages(j["session"], me()["tier"], after_id=j["last"])
        return out

    @app.delete("/api/clips/{clip_id}")
    def delete_clip(clip_id: int):
        u = tracker.user(PLAYER)
        with closing(sqlite3.connect(tracker.path)) as c:
            row = c.execute("SELECT video_path FROM clips WHERE id = ? AND user_id = ?", (clip_id, u["id"])).fetchone()
        if row is None:
            raise HTTPException(404, "Clip not found")
        tracker.delete_clip(clip_id, UPLOADS)
        chat.delete_clip_messages(clip_id)
        (UPLOADS / f"{Path(row[0]).stem}.jpg").unlink(missing_ok=True)
        return {"ok": True}

    @app.get("/media/{kind}/{ident}")
    def media(kind: str, ident: str):
        if kind == "thumb":
            if not re.fullmatch(r"[0-9a-f]{12}", ident):
                raise HTTPException(404)
            path = UPLOADS / f"{ident}.jpg"
        elif kind in ("contact", "preview") and ident.isdigit():
            with closing(sqlite3.connect(tracker.path)) as c:
                row = c.execute("SELECT report_dir FROM clips WHERE id = ?", (int(ident),)).fetchone()
            if not row or not row[0]:
                raise HTTPException(404)
            path = Path(row[0]) / ("contact.png" if kind == "contact" else "preview.webp")
        else:
            raise HTTPException(404)
        if not path.exists():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    # ── progress ──────────────────────────────────────────────────────────────────
    @app.get("/api/progress")
    def get_progress(period: str = "week", delivery: str | None = None):
        if period not in ("day", "week", "month"):
            raise HTTPException(400, "period must be day, week or month")
        if delivery is not None and delivery not in (*DELIVERIES, progress_mod.UNRECORDED):
            raise HTTPException(400, f"delivery must be one of {[*DELIVERIES, progress_mod.UNRECORDED]}")
        return progress_mod.progress(tracker, PLAYER, period, delivery=delivery)

    return app


def _last_message_id(chat: Chat, sid: int) -> int:
    with closing(sqlite3.connect(chat.t.path)) as c:
        return c.execute("SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?", (sid,)).fetchone()[0]


def _thumbs_for_session(tracker: Tracker, sid: int) -> list[Path]:
    with closing(sqlite3.connect(tracker.path)) as c:
        return [UPLOADS / f"{Path(r[0]).stem}.jpg" for r in c.execute("SELECT video_path FROM clips WHERE session_id = ?", (sid,))]


def _thumbnail(video: Path, out: Path, width: int = 480) -> None:
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if ok:
        h = round(frame.shape[0] * width / frame.shape[1])
        cv2.imwrite(str(out), cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA))


def protocol_page(md: str) -> str:
    """Minimal Markdown -> HTML for the filming protocol (headings, lists, tables, code, bold, inline code)."""
    import html as h

    def inline(s: str) -> str:
        s = h.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)

    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(h.escape(lines[i]))
                i += 1
            out.append(f"<pre>{chr(10).join(block)}</pre>")
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line.lstrip('#').strip())}</h{level}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            i -= 1
            head, *body = rows
            out.append("<div class='scroll'><table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</table></div>")
        elif re.match(r"^\s*(- |\d+\. )", line):
            ordered = bool(re.match(r"^\s*\d+\. ", line))
            items = []
            while i < len(lines) and (re.match(r"^\s*(- |\d+\. )", lines[i]) or (lines[i].startswith("  ") and items)):
                if re.match(r"^\s*(- |\d+\. )", lines[i]):
                    items.append(re.sub(r"^\s*(- |\d+\. )", "", lines[i]))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            i -= 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif line.strip():
            para = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||```|\s*- |\s*\d+\. )", lines[i + 1]):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{inline(' '.join(para))}</p>")
        i += 1
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>CoachMe Filming Guide</title>
<link rel="stylesheet" href="/static/app.css"></head>
<body class="doc"><main class="doc-main"><a class="doc-back" href="/">← Back to CoachMe</a>{"".join(out)}</main></body></html>"""


def lan_ip() -> str:
    """The machine's address on the local network (no packets are sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="CoachMe local web app")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", help="SQLite file (default from coaching/settings.yaml)")
    args = ap.parse_args()
    app = create_app(args.db)
    print("\n  CoachMe is running")
    print(f"    On this computer:  http://localhost:{args.port}")
    print(f"    On your phone:     http://{lan_ip()}:{args.port}   (same Wi-Fi)\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
