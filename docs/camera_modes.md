# Camera modes: side-on and front-on

Status: **proposal.** Side-on is the only mode CoachMe measures today. The front-on mode is recorded and
explained, but **no front-on metrics are built**, so the shots that need it stay inactive.

## Why two modes

A side-on camera sees movement along the pitch (forward, back, up, down) and nothing across it. Two things the
shots depend on happen across the pitch:

- **Head inside the line of the ball** (pull, hook): the head's position relative to the ball's line is a
  sideways distance, pointing straight at a side-on camera.
- **Back and across** (square cut, late cut): the "across" part of the back-foot movement is towards or away
  from a side-on camera.

Hip and shoulder rotation (the X-factor) is also a turn about the vertical axis, which a side-on camera sees
only as a change in apparent width.

## The two modes

| Mode | Shots | Camera position |
|---|---|---|
| **Side-on** | defensive, front-foot drive, flick, lofted, down the wicket | Square of the crease on the off side, outside the netting, hip height, 5–10 m ([filming_protocol.md](filming_protocol.md)) |
| **Front-on** | pull, hook, square cut, late cut | Behind the bowler's stumps, or straight in front of the batter at a safe distance behind a screen (protocol below) |

**What's built:**
- **Mode follows the shot.** It's set in `coaching/rules.yaml` (`camera_mode` per shot) and the player never picks
  it. CoachMe stores it with the session (`sessions.camera_mode`) and shows the matching filming tip when the
  session starts and with every upload prompt.
- **Validation.** A shot can't be activated while its camera mode has no metrics (`camera_modes.front_on.implemented: false`).

## Which camera can measure each point

**Key:**
- **side** = a side-on camera can measure it;
- **front** = needs front-on;
- **both** = each camera sees a different part (see the notes);
- **neither** = not measurable from pose video.

Measurable means measurable from body pose. CoachMe doesn't track the bat or the ball, so the wrists stand in for
the bat.

| Point | Drive | Defensive | Flick | Lofted | Down the wicket | Pull | Hook | Square cut | Late cut |
|---|---|---|---|---|---|---|---|---|---|
| 1 Definition and objective | neither | neither | neither | neither | neither | neither | neither | neither | neither |
| 2 Ball line and length | neither | neither | neither | neither | neither | neither | neither | neither | neither |
| 3 Ball speed, bounce, movement | neither | neither | neither | neither | neither | neither | neither | neither | neither |
| 4 Stance and initial position | both | both | both | both | both | both | both | both | both |
| 5 Footwork and movement | side | side | both | side | side | both | both | both | both |
| 6 Head and body positioning | both | both | both | both | side | both | both | both | both |
| 7 Shoulder and hip rotation | front | front | front | front | front | front | front | front | front |
| 8 Bat swing and bat path | both | both | front | side | side | front | front | front | both |
| 9 Grip, wrist and elbow | side | side | both | side | side | both | both | front | front |
| 10 Contact point, bat-face angle | side | side | both | side | side | both | both | both | side |
| 11 Timing and power | both | both | both | both | both | both | both | both | both |
| 12 Direction and field | neither | neither | neither | neither | neither | neither | neither | neither | neither |
| 13 Shot selection | neither | neither | neither | neither | neither | neither | neither | neither | neither |
| 14 Common mistakes | both | both | front | both | side | front | front | front | both |
| 15 Variations, drills, examples | neither | neither | neither | neither | neither | neither | neither | neither | neither |

**Notes per point.**
- **1, 3, 12, 13, 15.** These aren't movements.
  - Point 3 is covered by recording the delivery type.
  - Points 2 and 12 would need ball tracking. A front-on camera from behind the bowler is the natural view for the ball's line, if ball
    tracking is ever added.
- **4 Stance.** Side: knee flex and the weight forward or back, plus the forward and back part of a trigger. Front:
  eyes level, head over off stump or middle, open or closed stance, the "across" part of a trigger.
- **5 Footwork.**
  - Side for front-foot strides: stride length and timing, and the advance down the pitch.
  - For the flick, pull and hook, side sees the back or forward step and front sees the move across to the line.
  - For the cuts, the important part is **across** (front). Side only sees how far back the foot went.
- **6 Head and body.**
  - Side: head over the front or back foot, head travel forward or back, head height.
  - Front: falling over to the off side, and the head inside or outside the line of the ball (pull, hook) or
    over the ball (cuts).
  - Down the wicket is side only, because a front-on camera can't judge the advance distance well.
- **7 Rotation.** Pelvis and shoulder rotation about the vertical axis needs front-on or 3D for every shot.
  - This is the one important gap for the **lofted** shot. Its best-studied power variable (the X-factor, Peploe
    et al. 2019) is front-on, but the shot is filmed side-on.
  - A second, front-on clip of the lofted shot could be added later.
- **8 Bat path.** Side sees the backlift height and the vertical arc. Front sees whether the bat comes down
  straight or across the line, and the horizontal swing of the cross-bat shots.
- **9 Elbows.** Side for a high front elbow and front-arm extension in front-foot shots. Front for arms
  extending away from the body (cuts).
- **10 Contact point.** Side sees ahead of, under or behind the body: the front knee and head for drives, and
  behind the hip for the late cut. Front sees inside or outside the line, and the width of a cut.
- **11 Timing.** Event timing (stride, downswing, contact) works from either camera at 60 fps.
- **14 Common mistakes.** Each shot uses the camera that sees its main dismissal cause:
  - flick: playing across the line (front);
  - pull and hook: not getting inside the line (front);
  - square cut: no width or no move across (front);
  - drive: head behind the ball (side) or falling over (front).

## Front-on filming protocol

For the pull, hook, square cut and late cut. **This mode isn't analysed yet.** Clips filmed this way are for
data collection ([data_collection.md](data_collection.md)) until the front-on metrics exist.

### Safety first

- **The phone is never in the line of the ball.** Nothing goes on the pitch or in front of the batter unless
  there is a net or rigid screen (L-screen) between them.
- **The phone is protected.** It goes behind the netting at the bowler's end, or behind a screen. A straight hit or
  a deflection must hit the net or screen, not the phone or the person holding it.
- **Keep clear of the bowler's path.** The tripod stays out of the run-up, the delivery stride and the follow-through. Check
  the spot with the bowler before the first ball.
- **With a bowling machine,** the phone goes behind the machine and its feeder, never in front or beside the
  exit.
- **Never fetch or adjust the phone while balls are being delivered.** Stop the session first.
- **Helmets are mandatory** for every pull and hook clip, and for cuts against short balls.
- **Supervise short-ball sessions.** Start with tennis or soft balls.

### Position

**Option A (preferred): behind the bowler's stumps.**
- Tripod behind the bowler's-end net or screen, in line with the stumps.
- Move about 0.5–1 m to the side if the bowler blocks the batter during the delivery stride. The batter is only
  briefly hidden at release; what matters is release to contact.
- Height about 1.5–2 m, so the camera sees over the bowler's follow-through.
- In a net lane this is about 18–22 m from the batter. Use the phone's telephoto lens if it has one, not digital
  zoom, and set the zoom before recording.

**Option B: straight in front of the batter, behind a screen.**
- Only with a net or L-screen fully between the batter and the phone, and at least 10 m away.
- Throwdowns and sidearm feeds are usually done from behind such a screen, so the phone can sit next to the
  feeder, behind the same screen.

### Framing

- **Landscape, on a tripod. Don't zoom or move the phone during a clip.** Moving or zooming triggers CoachMe's
  "camera moved" guard, as with side-on clips.
- **Whole body in frame,** feet to the top of the bat at the top of the backlift, plus a margin on both sides for
  the step across. The batter fills about half the frame height.
- **60 fps if available;** 30 fps at minimum.
- **Start recording before the bowler starts their run-up** (or before the machine feed) and stop after the
  follow-through. One shot per clip.
- **Don't film into the sun or a bright window** behind the batter.

### Recorded with each clip

The same as side-on: the delivery type. Also note the camera position (A or B) and the approximate distance, in
the clip sheet ([data_collection.md](data_collection.md)).

## Front-on metrics (not built)

The planned front-on metrics are listed in [proposed_metrics.md](proposed_metrics.md):
- `head_lateral_offset`
- `back_foot_across`
- `hip_shoulder_separation`
- `contact_width`

Building them needs:
1. a front-on world frame (the batter faces the camera, x = across the pitch);
2. phase detection for back-foot shots, because today's phases look for a front-foot stride;
3. a guard rule for back-foot shots, because "no front-foot stride" would reject every pull;
4. front-on clips with coach ratings to check them against.
