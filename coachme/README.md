# CoachMe

A local, chat-style web app for the CricVision coaching engine. It runs FastAPI with a plain HTML/CSS/JS front
end. There are no cloud services and no AI chat API: every message is templated from the report and tracking
data.

## Start it (Windows, PowerShell, from the project folder)

```powershell
py -3 -m coachme
```

It prints two addresses:

- **On this computer:** http://localhost:8000
- **On your phone:** `http://<this PC's Wi-Fi IP>:8000`. The phone must be on the same Wi-Fi. The first time,
  Windows may ask whether Python can accept connections on private networks; allow it.

Options:
- `--port 8001` serves on another port.
- `--db path\to\file.db` uses another database. The default is `data/cricvision.db`, the same one the
  `coaching.tracking` commands use.

Stop the server with Ctrl+C. If you started it hidden in the background, run:

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | ? CommandLine -like '*coachme*' | % { Stop-Process -Id $_.ProcessId }
```

## What's where

| Path | What it holds |
|------|---------------|
| `coachme/server.py` | API, upload handling, background analysis job with live status, deletes, phone URL |
| `coachme/chat.py` | message storage and all templated replies (result, couldn't analyse, weekly summary, drills, limits) |
| `coachme/progress.py` | sidebar Day / Week / Month stats, arrows, streak, most improved / needs work, trend charts |
| `coachme/static/` | `index.html`, `app.css` (light and dark themes), `app.js` |
| `data/coachme/uploads/` | uploaded videos and thumbnails |
| `data/coaching/reports/<db>/user<N>/clip<M>/` | per-clip report, contact frame and skeleton preview |

## Notes

- **Test user.** There is one user, "Player". The ⚙ menu next to the name switches Free / Premium. It also has a
  testing-only switch that shows results even when a clip fails the "can't analyse" guard; those results carry a
  banner saying so.
- **Tiers** come from `coaching/rules.yaml -> tiers` (`show`, `max_corrections`, `drills`, `progress`,
  `max_clips_per_week`).
- **Deleting** a clip or session removes its uploaded video, thumbnail, raw pose landmarks and report. Videos
  added through the command-line tracker are never deleted, because they are your own files.
- **No login.** The server listens on every network interface (`0.0.0.0`), so anyone on the same Wi-Fi can open
  it. Only run it on a network you trust.
- **Delivery type.** A new session asks for the shot, then what the player is facing (bowler, bowling
  machine, throwdowns, sidearm). Progress only compares sessions against the same delivery type; the sidebar
  shows a picker when there's more than one.
- **Camera mode.** It's picked automatically from the shot: side-on for today's shots; front-on for the pull,
  hook and cuts once they're activated. The upload prompt shows the matching filming tip and guide, and the top
  bar shows the mode. The front-on guide is at `/protocol/front_on`.
