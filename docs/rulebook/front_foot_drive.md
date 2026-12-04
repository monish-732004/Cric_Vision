# Front-foot drive

`rules.yaml`: `front_foot_drive` (**active**, placeholder thresholds). It isn't one of the classifier's 8
classes; players choose it themselves. It covers the cover, off, straight and on drive. Most of the research
evidence in this project is for this shot (the off-drive). Descriptions are to be confirmed by a coach.
Camera mode: **side-on**. Sources: Taliep 2008 (T), Peploe 2014 (P14), the Peploe 2016 thesis (P16, §5.2: 29
elite batters against a bowling machine).

### 1. Definition and objective
A front-foot stroke played with a full face and a straight bat to a full ball, hitting along the ground
through the off side, straight or the on side. The aim is runs with low risk.
- **Side-on measurable:** no (not a movement).
- **CoachMe checks:** none.
- **Evidence:** none needed.

### 2. Ball line and length
A full-length ball (half volley) on or just outside off stump for the off and cover drive; straighter for the
straight and on drive.
- **Side-on measurable:** no. The ball isn't tracked, and the line is sideways to the camera.
- **CoachMe checks:** none.
- **Evidence:** in Taliep 2008, skilled batters identified the half volley more often: 90 ± 12% vs
  72 ± 18%, P = 0.017 (Table 2.2).

### 3. Ball speed, bounce and movement
Driving against pace, swing or seam needs a later commitment.
- **Side-on measurable:** no (ball not tracked). The delivery type is recorded instead.
- **CoachMe checks:** delivery type (bowler, bowling machine, throwdowns or sidearm) is recorded per session.
  Progress is only compared within one type.
- **Evidence:** in Peploe, King & Harland 2014 (abstract), ball speed and release-to-impact time differed
  between machine, Sidearm and bowler. Batters moved earlier against the machine and earlier with the stride
  against Sidearm. Taliep 2008 (perception chapter): skilled batters detected slower balls more often,
  83.0% vs 69.5%, P = 0.018.
  P14 (full text) §3.1: machine 82.0 mph, bowler 77.1 mph, Sidearm 63–64 mph. P16 §8.4.1: shorter stride and
  less forward travel against bowlers than against the machine or Sidearm.

### 4. Stance and initial position
A balanced, side-on stance with weight even or slightly forward.
- **Sub-point, head and eyes in the stance:** the head is slightly forward and the eyes are level.
- **Side-on measurable:** partly. Head position along the pitch and knee flex are visible; eyes level and
  sideways alignment aren't.
- **CoachMe checks:** none yet.
- **Evidence:**
  - Head further forward of the base in the stance: 155 ± 65 vs 90 ± 62 mm, P = 0.017 (Taliep 2008,
    Table 2.4).
  - Front shoulder ahead of the front toe: 78 ± 55 vs 27 ± 72 mm, P = 0.065, a tendency (Table 2.3).
  - Weight even or slightly forward in both groups (§2.5.2).
  - P16 §5.2.3:
    - stance width 0.519 ± 0.082 m (170% of shoulder width, wider than the manuals advise);
    - centre of mass 63 ± 9% towards the front foot at release;
    - front knee 142 ± 9°, back knee 147 ± 10°;
    - thorax flexed −40 ± 8°.

### 5. Footwork and movement
A stride with the front foot towards the pitch of the ball.
- **Sub-point, trigger or preparatory movement:** a small foot movement before the ball is released, most
  often the back foot moving back and across.
- **Sub-point, foot-movement timing:** when the stride starts relative to the ball.
- **Side-on measurable:**
  - stride length: yes;
  - trigger: partly (the "back" part is visible, the "across" part isn't);
  - timing relative to contact: yes;
  - timing relative to ball release: no, unless the bowler is in frame.
- **CoachMe checks:**
  - `stride` (active);
  - `trigger_movement` (proposed);
  - `stride_timing` (proposed).
- **Evidence:**
  - Trigger used by 70% of skilled vs 20% of less-skilled batters, and 71% of triggers were back and across
    (Taliep 2008 §2.4.3).
  - Stride onset after release: 0.24 ± 0.10 vs 0.16 ± 0.15 s, P = 0.101, not significant (§2.4.6).
  - Stride length did not differ: 910 ± 30 vs 890 ± 320 mm, P = 0.65 (§2.4.6).
  - P14 §3.2: stride starts before impact: bowler 0.383 ± 0.073 s, machine 0.399 ± 0.062 s, Sidearm
    0.450 s. It ends before impact: bowler 0.070 s, machine 0.065 s, Sidearm 0.086–0.094 s.
  - P16 §5.2.2: the stride lasts 0.357 ± 0.067 s and ends 0.058 ± 0.050 s before impact.
  - P16 §5.2.5: stride 0.396 ± 0.125 m (≈ 0.76 torso lengths, rough conversion); longer to wider balls
    (r = 0.433, §5.2.9).
  - P16 §5.2.3: only 15 of 29 elite batters used a trigger, in six patterns. So "no trigger" isn't a fault on
    its own.
  - **Suggested starting values (`rules.yaml`):**
    - stride start ≈ 0.38–0.45 s before contact;
    - foot down ≈ 0.06–0.09 s before contact.

    Both are per delivery type and await coach approval.

### 6. Head and body positioning
The head leads the stroke and sits over or beyond the front knee at contact. Eyes level; weight transfers
forward.
- **Sub-point, head and eyes:** the head is still and the eyes level into contact.
- **Side-on measurable:**
  - head forward or back and up or down: yes;
  - eyes level: partly;
  - head falling to the off side: no (needs front-on).
- **CoachMe checks:**
  - `head_over_knee` (active);
  - `head_still` (active);
  - `head_forward_of_base` (proposed).
- **Evidence:**
  - Head forward of the base at contact: 304 ± 59 vs 193 ± 102 mm, P = 0.003. Also at the top of the
    backlift: 207 ± 88 vs 130 ± 68 mm, P = 0.049 (Taliep 2008, Table 2.4).
  - The head tracks the whole-body centre of mass, with slopes 0.9–1.0 (Table 2.6).
  - P16 §5.2.6: at impact the eyes (0.081 ± 0.123 m) and front knee (0.078 ± 0.043 m) were equally far
    behind the front foot, so head ≈ level with the knee. The head moved 0.027 m forward after foot-down.
  - **Suggested starting values:**
    - `head_forward_of_base` ≈ 0.59 ± 0.11 torso lengths: a ROUGH conversion of 304 ± 59 mm, approximate, from
      shadow strokes;
    - `head_over_knee` ≈ 0.0 torso lengths (P16).

    See [../research_findings.md](../research_findings.md) §1. Both await coach approval.

### 7. Shoulder and hip rotation
A side-on body through contact, with the front shoulder leading. Hips don't open too early.
- **Side-on measurable:** partly. Rotation is mostly about the vertical axis, which a side-on camera only sees
  through apparent shoulder and hip width.
- **CoachMe checks:** none yet.
- **Evidence:**
  - Hip angle at contact 35 ± 8° vs 45 ± 14°, P = 0.071: a tendency for less-skilled batters to open the hips
    more.
  - Shoulder angle did not differ: 47 ± 9° vs 48 ± 17° (Taliep 2008, Table 2.5).
  - P16 §5.2.6: the Z-factor (pelvis–thorax separation) peaked at 15 ± 7° about 0.089 s before impact. There is
    a proximal-to-distal kinetic chain (Table 5.1).
  - **Camera:** front-on ([../camera_modes.md](../camera_modes.md)).

### 8. Bat swing and bat path
A straight downswing through the line, with a full follow-through or a checked one.
- **Sub-point, backlift:** height and direction. Lifting towards 2nd slip is normal.
- **Side-on measurable:** partly. The wrists stand in for the bat; the bat itself isn't tracked.
- **CoachMe checks:** none yet.
- **Evidence:**
  - Maximum backlift "angle out" 26 ± 16° vs 27 ± 13°, with no skill difference (Taliep 2008, Table 2.5).
  - Maximum bat speed 10.7 ± 2.7 vs 11.5 ± 3.1 m/s, no difference, peaking about 0.02 s before contact
    (§2.4.8).
  - Lower maximum bat speed against a bowling machine: 18.9 vs 20.4 m/s against bowlers (P14 §3.4).
  - P16 §5.2.4: a looped, levered backswing (bat −149 ± 13° at the top, hands close to the body), against the
    manuals' "straight over the stumps". Downswing 0.186 ± 0.032 s; peak bat speed 19.16 ± 1.75 m/s.

### 9. Grip, wrist and elbow positioning
A high front elbow; the top hand controls, the bottom hand is relaxed.
- **Sub-point, grip:** the hands together, with the V's in line.
- **Side-on measurable:** front elbow height yes; grip no.
- **CoachMe checks:** `high_front_elbow` (active), `front_elbow_angle` (proposed).
- **Evidence:** P16 §5.2.6.
  - The front elbow extended 11 ± 16° in the downswing to 124 ± 17° at impact; the back elbow was 102 ± 11°.
  - Wrist cocking was 110 ± 8° early in the downswing and 145 ± 12° at impact.
  - Front-arm peak speeds came with the trunk's, which the thesis reads as the top hand controlling direction.

### 10. Contact point and bat-face angle
The ball is met under the eyes, next to the front pad, with the full face presented.
- **Side-on measurable:** contact point along the pitch partly (wrists relative to the front knee); bat face
  no.
- **CoachMe checks:** none yet. The contact frame is shown to Premium users.
- **Evidence:** P16 §5.2.6. The bat was 0.035 ± 0.146 m ahead of the front knee and 0.063 ± 0.103 m ahead of
  the eyes at impact. On average that's under the eyes, as the manuals say, but with large spread.

### 11. Timing and power generation
Power comes from timing and weight transfer, not force.
- **Sub-point, foot-movement timing:** see point 5.
- **Side-on measurable:** partly (wrist speed as a stand-in for the bat; timing relative to contact).
- **CoachMe checks:** `stride_timing`, `stride_land_timing` and `downswing_time` (proposed).
- **Evidence:** bat speed peaks about 0.02 s before contact (Taliep 2008 §2.5.7).
  - P14 §3.2: stride timing depends on the delivery method.
  - P16 §5.2.2 and ch. 7: the downswing (0.186 ± 0.032 s) is the most consistent part of the stroke.
  - P16 §5.2.9 Q2: foot-down is coupled to the ball's bounce.

### 12. Shot direction and field placement
Cover, extra cover, mid-off, straight or mid-on, depending on line and foot placement.
- **Side-on measurable:** no (ball direction isn't tracked).
- **CoachMe checks:** none.
- **Evidence:** none found.

### 13. Shot selection and match situation
Drive only full balls. A good-length ball calls for defence.
- **Side-on measurable:** no. The player chooses the shot; the classifier only hints.
- **CoachMe checks:** none.
- **Evidence:** skilled batters picked the half volley correctly more often: 90% vs 72%, P = 0.017 (Taliep
  2008).

### 14. Common mistakes and dismissal risks
- Head falling back or away.
- No trigger movement or a late stride.
- Driving at wide or short balls (edge to the slips or keeper).
- Hips opening early.
- Playing away from the body.
- **Side-on measurable:** partly (head position and stride yes; edges and the off-side fall no).
- **CoachMe checks:** `head_over_knee`, `stride` and `balanced_finish` (active).
- **Evidence:** less-skilled batters had the head further back throughout (Table 2.4), used triggers less
  (20% vs 70%) and showed a tendency to more open hips (Taliep 2008).

### 15. Variations, drills and famous examples
- **Variations:** cover, off, straight and on drive; checked vs full follow-through.
- **Drills:** placeholders in `rules.yaml` until a coach provides them.
- **Examples (to be confirmed):** classic cover drives by Sachin Tendulkar and Virat Kohli.
- **Side-on measurable:** no (content).
- **CoachMe checks:** `balanced_finish` (active).
- **Evidence:** all skilled and 70% of less-skilled batters used a checked follow-through, and both are coached
  as correct (Taliep 2008 §2.4.9).
  - P16 §5.2.7: 245 of 276 elite drives were checked.
  - Full follow-throughs went with wider balls and faster bats (20.94 vs 18.94 m/s, §5.2.9 Q6).
