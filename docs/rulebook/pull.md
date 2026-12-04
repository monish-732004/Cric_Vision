# Pull

`rules.yaml`: `pull` (**inactive**, awaiting a coach), family **back foot**, camera mode **front-on**
([camera_modes.md](../camera_modes.md)). Classifier class: `pull`.

**Safety:** a helmet is mandatory for every clip, because these are short balls.

**Evidence:** the Peploe 2016 thesis (P16, §5.3) describes 27 elite batters' pulls against a bowling machine,
and chapter 8 compares delivery methods. Everything below is against a machine unless stated. Descriptions are to
be confirmed by a coach.

**Two findings go against the usual coaching advice:**
- **Back foot:** not every elite batter stepped back.
- **Contact:** it was well outside the line of the head on average.

A coach must decide how CoachMe treats both (see points 5 and 6).

### 1. Definition and objective
A cross-bat back-foot shot to a short ball at about waist to chest height, hit to the leg side. The aim is to
punish short bowling.
- **Side-on measurable:** no (not a movement). **Camera:** neither.
- **CoachMe checks:** none.
- **Evidence:** none needed.

### 2. Ball line and length
Short, at the body or slightly outside off, reaching waist to chest height.
- **Side-on measurable:** no. **Camera:** neither (no ball tracking).
- **CoachMe checks:** none.
- **Evidence:** P16 §5.3.1. The pull ball bounced at 45.5% of flight (drive: 85%). At impact it was 1.334 ± 0.196 m
  high and 0.332 ± 0.181 m outside middle stump, at 77.9 ± 3.6 mph.

### 3. Ball speed, bounce and movement
Pace and bounce decide pull or hook. Inconsistent bounce is the main danger.
- **Side-on measurable:** no. The delivery type is recorded; short balls are needed (see
  [data_collection.md](../data_collection.md)). **Camera:** neither.
- **CoachMe checks:** delivery type per session.
- **Evidence:** P16 §8.4.2. Technique differed by delivery method:
  - Against the machine and Sidearm: higher backswing, more elbow extension.
  - Against the Sidearm: the head and centre of mass went further back.
  - Against bowlers: batters stayed more flexed forward, ready for a full ball.

### 4. Stance and initial position
The usual stance; ready to go back.
- **Sub-point, head and eyes in the stance:** level and still.
- **Side-on measurable:** partly. **Camera:** both.
- **CoachMe checks:** none.
- **Evidence:**
  - P16 §5.3.3. Stance width 0.529 ± 0.090 m (171% of shoulder width); centre of mass at 59 ± 8% towards the
    front foot at release; front knee 139 ± 7°, back knee 141 ± 9° at release.
  - Eyes 0.058 ± 0.069 m outside middle stump (right-handers 0.080, left-handers 0.011; §5.3.9 Q1).

### 5. Footwork and movement
The back foot moves back (and often across) to make room and height; weight shifts onto it. Some players
pull off the front foot.
- **Sub-point, trigger or preparatory movement:** 18 of 27 elite batters used one (P16 §5.3.3):
  - 7 forward press;
  - 5 back then press;
  - 4 both feet back and across;
  - 1 back foot forward then press;
  - 1 back foot back only.
- **Sub-point, foot-movement timing:** weight transfer starts 0.183 ± 0.121 s after release (very variable).
- **Side-on measurable:** partly. The "back" part is visible; the "across" part is towards the camera.
  **Camera:** both.
- **CoachMe checks:** `back_foot_back` (inactive) and `trigger_movement` (proposed).
- **Evidence:** P16 §5.3.5. **Only 16 of 27 moved the back foot back:**
  - 13 back then swivelled;
  - 2 back without swivelling;
  - 1 back and jumped.

  The other 11:
  - 6 swivelled on the back foot without moving it back;
  - 4 stood still;
  - 1 stepped forward.

  **For the coach:** should `back_foot_back` be a check at all, or only a note?

### 6. Head and body positioning
The head inside the line of the ball, eyes level, body balanced over the back foot.
- **Sub-point, head and eyes:** watch the ball onto the bat.
- **Side-on measurable:** head travel and height yes; inside the line **no**. **Camera:** both. Front-on is
  needed for the line.
- **CoachMe checks:**
  - `head_inside_line` (inactive; front-on);
  - `head_still` (inactive);
  - `head_goes_back` (proposed).
- **Evidence:** P16 §5.3.5–5.3.6.
  - **Head and body travel:**
    - The head moved 0.289 ± 0.102 m **back** (≈ 0.56 torso lengths) and 0.162 ± 0.090 m **up** from the start
      of weight transfer to impact.
    - The centre of mass went 0.160 m back and finished at 41% from back to front foot.
    - The eyes were 0.288 ± 0.110 m behind the front foot at impact.
    - This goes against the manuals' "weight forward" (Woolmer 2008; ECB 2009).
  - **Head line at contact:** the bat was 0.286 ± 0.131 m **outside** the line of the head. This goes against
    "hit near the line of the head" (MCC 1987).
  - **For the coach:**
    - A vertical "head still" check doesn't fit a shot where the head rises about 0.3 torso lengths.
    - "Head inside the line" may need a tolerance.

### 7. Shoulder and hip rotation
Strong rotation of the hips and shoulders to swing the bat across the line.
- **Side-on measurable:** no (rotation about the vertical axis). **Camera:** front.
- **CoachMe checks:** `rotation` (inactive; front-on).
- **Evidence:**
  - P16 §5.3.4 and §5.3.6. Z-factor (pelvis–thorax separation) 8 ± 5° at the top of the backswing, maximum
    10 ± 5° about 0.163 s before impact, −9 ± 7° at impact. X-factor maximum 13 ± 10°.
  - Table 5.2: little evidence of a proximal-to-distal kinetic chain, unlike the drive.

### 8. Bat swing and bat path
A horizontal bat, swung from high to low, rolling the wrists to keep the ball down.
- **Sub-point, backlift:** a high backlift helps. P16 §5.3.9 Q4: the bat's centre of mass was higher at the
  top of the backswing than for the drive (1.371 vs 1.128 m, p < 0.001). The bat angle was the same
  (−152 ± 15° vs −149 ± 13°).
- **Side-on measurable:** partly (wrists). **Camera:** front.
- **CoachMe checks:** `downswing_time` (proposed).
- **Evidence:**
  - P16 §5.3.4: hands moved 0.212 m up and 0.166 m back in the backswing; a looped path and a very open face
    (bat angle Z −72 ± 17°).
  - Downswing 0.208 ± 0.029 s (§5.3.2).

### 9. Grip, wrist and elbow positioning
Arms extended at contact, then the wrists roll over.
- **Sub-point, grip:** usual.
- **Side-on measurable:** grip no; elbows partly. **Camera:** both.
- **CoachMe checks:** `arms_extend` (proposed).
- **Evidence:**
  - P16 §5.3.6. Front elbow extended 27 ± 20° to 140 ± 21° at impact. Back elbow extended 72 ± 19° to
    127 ± 17°. Wrist cocking went to a minimum of 104 ± 11°, then uncocked to 160 ± 11° at impact.
  - More elbow extension against the machine and Sidearm than against bowlers (§8.4.2).

### 10. Contact point and bat-face angle
In front of the body, at arm's length, with the face rolled over.
- **Side-on measurable:** in front of the body yes; outside the line no; face no. **Camera:** both.
- **CoachMe checks:** none yet.
- **Evidence:** P16 §5.3.6. The bat was 0.588 ± 0.110 m in front of the eyes and 0.286 ± 0.131 m outside their
  line at impact. Front knee 165 ± 13°, back knee 151 ± 13°.

### 11. Timing and power generation
Rotation plus the ball's pace.
- **Sub-point, foot-movement timing:** see point 5.
- **Side-on measurable:** partly. **Camera:** both.
- **CoachMe checks:** `downswing_time` (proposed).
- **Evidence:** P16 §5.3.6 and §5.3.9 Q6. Peak bat speed was 21.71 ± 2.01 m/s and ball speed 21.41 ± 3.96 m/s.
  Both were higher than for the drive (19.16 and 19.01 m/s).

### 12. Shot direction and field placement
Mid-wicket to square leg, along the ground or over the top. Watch for deep square and deep mid-wicket.
- **Side-on measurable:** no. **Camera:** neither.
- **CoachMe checks:** none.
- **Evidence:** none found. P16 asked batters to hit in front of square on the leg side.

### 13. Shot selection and match situation
Short balls below shoulder height. Beware of bouncy pitches and a set leg-side field.
- **Side-on measurable:** no. **Camera:** neither.
- **CoachMe checks:** none.
- **Evidence:** none found.

### 14. Common mistakes and dismissal risks
- Top edge from not getting inside the line.
- Hitting it in the air to a deep fielder.
- Lbw when the ball keeps low.
- Getting hit (safety).
- **Side-on measurable:** partly. **Camera:** front.
- **CoachMe checks:** `back_foot_back`, `head_still` and `balanced_finish` (inactive).
- **Evidence:** none found on mistakes. P16 describes successful elite pulls only.

### 15. Variations, drills and famous examples
- **Variations:**
  - Back and swivel, swivel on the spot, standing still, front-foot pull. All were used by elite batters (P16
    §5.3.5).
  - Rolling the pull down vs pulling in the air.
- **Drills:** placeholders, with helmet and supervision.
- **Examples (to be confirmed):** Ricky Ponting and Rohit Sharma.
- **Side-on measurable:** no. **Camera:** neither.
- **CoachMe checks:** none.
- **Evidence:** P16 §5.3.5 (the foot-movement variations).
