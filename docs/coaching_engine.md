# CricVision coaching engine: design notes

These are working notes for the MVP command-line prototype (`coaching/`). The run instructions are in
`coaching/README.md` (Step 5).

## Decisions

- **Shot choice.** The user picks the shot at the start of a session ("What are you practising today?").
  Every clip in the session inherits it. The frozen classifier (`predict_shot`) only offers a "did you
  mean…?" hint, when its tag is confident and maps to a different supported shot, plus a top-2 one-tap list.
  It never overrides the user's choice. It has no drive class, so it can never suggest a drive.
- **"Can't analyse" guard** (`coaching/guard.py`, limits in `coaching/settings.yaml`). The report gives no
  corrections, only the reason and a re-filming tip, if any of these is true:
  - contact is in the first 15 % of the clip;
  - no front-foot stride or landing is detected;
  - the camera zoomed, panned or cut;
  - pose tracking switched between people;
  - more than 20 % of frames have no pose or low-visibility key joints.
- **Metric definitions** are engineering defaults, each marked "definition to be confirmed by coach" in
  `coaching/rules.yaml`. All thresholds and drills are placeholders until a coach sets them.
- **Pose model** is a setting (`pose_model` in `coaching/settings.yaml`: lite, full or heavy). Lite stays the
  default until `scripts/compare_pose_models.py` has been run on phone clips.

## Progress tracking and tiers (Steps 3–4)

- **Storage.** `coaching/tracking.py` keeps everything in SQLite at `data/cricvision.db`. The tables are
  `users` (tier, handedness), `sessions` (date, shot), `clips` (date, ISO week, shot, analysable, score, report
  folder), `metrics`, and `check_results`, which holds pass/fail per check and is needed for pass rates.
- **What counts.**
  - Clips the guard rejects are stored but never enter averages or pass rates.
  - Rejected clips don't use a free user's weekly allowance either, so a bad recording doesn't cost the
    player a clip.
- **Tiers.** The split lives in `rules.yaml -> tiers` and each check's `tier` field.

  | | Free | Premium |
  |---|---|---|
  | Shot | yes | yes |
  | Overall score | yes | yes |
  | Corrections | the top correction from a free-tier check, no drill | all corrections, with drills |
  | Detail | — | contact frame, phases, checks and measurements |
  | Progress | — | weekly summary and monthly trend |
  | Clips per week | at most 5 analysed | unlimited |

  The free report says how many corrections Premium would add.

## Known limitations

- **Sideways head movement is invisible side-on.** From a side-on camera the engine sees forward/back and
  up/down movement only. Falling over to the off or leg side needs a front-on camera, planned for a future
  version.
- **Single-person tracking.** MediaPipe tracks one person. If the bowler or someone else is picked up, the
  engine detects the switch and refuses the clip rather than guessing. Left as is until phone clips are
  recorded.
- **2D only.** Depth (z) from a single camera isn't reliable, so all measurements are in the image plane, in
  torso lengths.

## Future ideas

- **"Tap the batter" fallback.** If more than one person is in frame, ask the user to tap the batter in the
  first frame. Then track the pose nearest that point, using MediaPipe's multi-pose mode, instead of refusing
  the clip.
- **Front-on second angle** for sideways head movement and bat path.
- **Calibrated shot hint.** The classifier's confidence is poorly calibrated (see `docs/final_results.md`).
  Temperature scaling on val could make the hint more useful without changing the frozen model.

## Update 2026-11-12: delivery type, all shots, research

- **Delivery type**: every session records bowler / bowling machine / throwdowns / sidearm (CLI
  `start-session --delivery`, CoachMe asks after the shot). It is stored on sessions and clips, shown on
  reports and result cards, and weekly, monthly and sidebar comparisons only ever compare one delivery type
  (Peploe, King & Harland 2014). Old sessions form a "Delivery not recorded" group; the database migrates itself.
- **All 8 shots + drive** are in `coaching/rules.yaml`. Only `forward_defensive` and `front_foot_drive` are
  `active`; the other seven are `active: false` (hidden, never evaluated) until a coach approves them and their
  new metrics are implemented. Research-backed `evidence`, `suggested_start` and `proposed_checks`
  (trigger movement, stride timing, head forward of base) are recorded but never used automatically.
- Docs: [research_findings.md](research_findings.md), [rulebook/](rulebook/), [data_collection.md](data_collection.md),
  [pose_model_plan.md](pose_model_plan.md), [datasets.md](datasets.md) ("what we can sell").

## Update 2026-11-13: camera modes, proposed metrics, full-text research

- **Camera mode per shot.**
  - `rules.yaml → camera_mode`: `side_on` for the defensive, drive, flick, lofted and down the wicket;
    `front_on` for the pull, hook and cuts. Mode details are under `camera_modes`.
  - The mode is stored on each session (`sessions.camera_mode`, migrated and backfilled from the shot).
  - CoachMe picks it from the shot and shows the matching filming tip; `/protocol/front_on` serves the
    front-on guide.
  - `rules.py` refuses to activate a shot whose camera mode has no metrics, which is front-on today.
  - Details: [camera_modes.md](camera_modes.md).
- **Proposed side-on metrics.**
  - `metrics.compute_proposed()` / `PROPOSED_UNITS` hold 13 metrics, unit-tested on synthetic landmarks.
  - These include trigger movement, stride and downswing timing, head travel, back-foot travel, lead elbow
    angle and extension, contact ahead of the front knee, and advance distance.
  - They are not called by reports and never shown to players.
  - Front-on metrics are listed but not built. See [proposed_metrics.md](proposed_metrics.md).
- **Research.**
  - Peploe 2014, Peploe et al. 2019 and the Peploe 2016 thesis are now read in full
    ([research_findings.md](research_findings.md)).
  - The pull now has direct evidence, and the drive has timing and angle values in units CoachMe uses.
  - New `suggested_start` values are in `rules.yaml` and still await a coach; no `good_range` changed.
  - Taliep's head-forward value is converted to a rough torso-length equivalent (≈ 0.59 torso lengths).
- **RTMPose** is installed for internal testing only and smoke-tested ([pose_model_plan.md](pose_model_plan.md)).
