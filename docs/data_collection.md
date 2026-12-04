# Data collection plan: 8 shots + front-foot drive

The goal is our own side-on phone footage that we're allowed to use commercially, for two purposes:

1. **Coaching validation.** Expert-rated clips to check that CoachMe's metrics and scores agree with a coach,
   and to let a coach set real thresholds.
2. **Shot recogniser retraining.** Replace the CricShot10k-trained model, which is non-commercial (see
   [datasets.md](datasets.md)).

Every clip follows the protocol for its shot's camera mode ([camera_modes.md](camera_modes.md)):
- **Side-on** ([filming_protocol.md](filming_protocol.md)): the defensive, drive, flick, lofted and down the
  wicket. Whole body in frame, phone on a tripod outside the netting, 5–10 m away, landscape, 60 fps if possible.
- **Front-on** ([camera_modes.md](camera_modes.md#front-on-filming-protocol)): the pull, hook, square cut and
  late cut. Phone behind the bowler's-end net or a screen, never in the line of the ball.
  - **If a second phone is available,** film these shots side-on at the same time. Several of their measures
    (head going back, back-foot travel, knee and elbow angles, downswing time) are side-on metrics that already
    exist.
  - **Also film the lofted shot front-on when possible:** its rotation (X-factor) needs that view.

## Consent and ownership (before the first clip)

- A written consent and licence form for every player covers filming, storing, use for training and
  evaluation, and commercial use. For under-18s it's signed by a parent or guardian.
- **Mostly adults at first.** Add juniors only once safeguarding (club welfare officer, guardian present) is
  set up.
- Clips are stored with a player ID, not a name.

## Target 1: expert-rated coaching clips

| | Target |
|---|---|
| Per shot | **40–50 rated clips** |
| Total | **about 320–400** for 8 shots, plus the drive. The classifier's "defensive" counts as the forward defensive here, so 9 coached shots in total. |
| Players | **at least 10–15**, a range of levels (club to academy and higher), both left- and right-handers |
| Per player per shot | about 3–5 clips at most, so no single player dominates a shot |
| Rating | One coach rates every clip on the rulebook points marked measurable. A second coach re-rates about 20% to measure agreement between raters. |

## Target 2: retraining the shot recogniser on our own footage

| | Target |
|---|---|
| Per shot | **150–300 clips** |
| Total | **about 1,200–2,400** across the 8 classifier classes |
| Labels | Shot name only, with no rating needed. Use the rulebook definitions, and especially *down the wicket = advancing down the pitch*, not CricShot10k's direction meaning. |
| Split | Group by player **and** session, never by clip, as in our CricShot10k work. |

The rated clips from Target 1 count towards Target 2.

## What each shot needs

| Shot | Delivery needed | Notes |
|---|---|---|
| Front-foot drive | Full balls / half volleys | Off, cover, straight and on drive; note which one |
| Defensive (forward) | Good-length balls on the stumps | |
| Flick | Full balls on leg stump / the pads | |
| Lofted | Full balls / slot balls | Note lofted drive vs leg-side slog. Needs space or a high net. |
| Down the wicket | **Spin** (a real spinner, or a spin machine) | The batter must stay in frame: film wider, about 8–10 m. |
| Pull | **Short balls**, waist to chest height | **HELMETS MANDATORY.** Supervised. |
| Hook | **Short balls**, shoulder height and above | **HELMETS MANDATORY.** Supervised; start with tennis or soft balls. |
| Square cut | **Wide short balls** outside off | |
| Late cut | Short balls outside off (less wide) | Say whether it was a square or late cut, as they're easy to confuse. |

**Record the delivery type for every clip:** bowler, bowling machine, throwdowns or sidearm. CoachMe sessions
already store it. For research clips, put it in the clip sheet too.

- Aim for a mix of delivery types for each shot.
- Note the bowler's pace or type (pace or spin) where known.
- Technique differs between delivery types (Peploe, King & Harland 2014), so don't let one type dominate a
  shot's data.

## Per-clip record (CSV next to the clips)

`clip_id, player_id, session_id, date, shot, delivery_type, bowler_type (pace/spin/machine setting),
batter_hand, level, camera_mode (side_on/front_on), camera_position (side-on / front-on A behind bowler / front-on B
behind screen), camera_distance_m, fps, helmet (y/n), coach_rating per point, coach_id, notes`

If two phones film the same ball, give both clips the same `clip_id` with a `_side` / `_front` suffix.

## Order of work

1. Front-foot drive and forward defensive first (the shots CoachMe already analyses), 40–50 rated clips each.
   Use these to set the real thresholds and to compare pose models ([pose_model_plan.md](pose_model_plan.md)).
2. Flick and lofted (front foot; reuse the same sessions).
3. Square cut and late cut (wide short balls; one session).
4. Pull and hook (short balls, helmets, supervised session).
5. Down the wicket (needs a spinner).
