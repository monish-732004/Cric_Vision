# Lofted shot

`rules.yaml`: `lofted` (**inactive**, awaiting a coach), family **power**. Classifier class: `lofted`, which
mixes lofted drives, leg-side slogs and off-side lofts.

Camera mode: **side-on**, except point 7 (rotation), which needs front-on.

The direct research is Peploe et al. 2019 (P19) and chapter 9 of the Peploe 2016 thesis (P16): range hitting,
straight back over a bowling machine, 20 batters from international to club. Both are now read in full. They
give which variables matter and their regression slopes, but **no target values** for elbow extension or wrist
uncocking. **Leg-side slogs were not studied.** Descriptions are to be confirmed by a coach.

### 1. Definition and objective
The ball is hit in the air over the infield, often for four or six. The aim is maximum runs, accepting some
risk.
- **Side-on measurable:** no (not a movement).
- **CoachMe checks:** none.
- **Evidence:** none needed.

### 2. Ball line and length
Full balls and half volleys (lofted drive), or a slot ball for a leg-side hit. Avoid good-length balls.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** P19 §2.1. Full length from a bowling machine (release 32.3 m/s, 25.0 ± 1.3 m/s after the
  bounce).

### 3. Ball speed, bounce and movement
Pace helps the ball travel. Spin needs footwork (see [down_the_wicket.md](down_the_wicket.md)).
- **Side-on measurable:** no. The delivery type is recorded.
- **CoachMe checks:** delivery type per session.
- **Evidence:** by analogy only (P14 §3.4, drive): lower bat speed against a bowling machine, 18.9 vs
  20.4 m/s against bowlers. The range-hitting studies used a machine only.

### 4. Stance and initial position
A balanced, slightly more open base for leg-side hits.
- **Sub-point, head and eyes in the stance:** still and level.
- **Side-on measurable:** partly.
- **CoachMe checks:** none.
- **Evidence:** none found for the lofted shot.

### 5. Footwork and movement
A clear front-foot stride to the pitch (lofted drive), or clearing the front leg (slog).
- **Sub-point, trigger or preparatory movement:** often bigger than for the drive.
- **Sub-point, foot-movement timing:** set the base before the downswing.
- **Side-on measurable:**
  - stride: yes;
  - clearing the front leg to leg: partly (that movement is sideways).
- **CoachMe checks:** `stride` (inactive).
- **Evidence:** P16 §9.3.3.1. The centre of mass's total forward travel added 4.3% to the bat-speed model.
  No lower-body variable entered the P19 model (§4). Trigger findings are for the drive only (Taliep 2008;
  P16 §5.2.3).

### 6. Head and body positioning
The head stays still and level through contact rather than lifting to watch the ball.
- **Sub-point, head and eyes:** the eyes stay on the contact point.
- **Side-on measurable:** yes (head vertical movement).
- **CoachMe checks:** `head_still` (inactive).
- **Evidence:** by analogy only, head position in the drive (Taliep 2008, Table 2.4).

### 7. Shoulder and hip rotation
Hip–shoulder separation (the "X-factor") at the start of the downswing stores power.
- **Side-on measurable:** partly. Transverse rotation shows only as apparent shoulder and hip width; front-on
  or 3D is better.
- **CoachMe checks:** `hip_shoulder_separation` (inactive).
- **Camera:** front-on (not built), the one important gap for this side-on shot
  ([../camera_modes.md](../camera_modes.md)).
- **Evidence:**
  - P19 Table 6: the X-factor at the start of the downswing was the best single predictor of maximum bat speed
    (28.0%), at +0.147 m/s per degree.
  - Maximum X-factor **25 ± 6°** (P19 §4), lower than golf (about 60°).
  - P16 §9.3.3.2: maximum Z-factor explained 41.6% in the best ball-speed trials.
  - P16 §9.3.3.1: a more side-on pelvis at the top of the backswing went with more bat speed.
  - **Suggested starting value:** about 25 ± 6°, awaiting a coach and a front-on camera.

### 8. Bat swing and bat path
A full, high backlift and an uninterrupted swing through the line, with a high finish.
- **Sub-point, backlift:** high and early.
- **Side-on measurable:** partly (wrists only).
- **CoachMe checks:** none.
- **Evidence:** wrist uncocking: P19 Table 6, +0.087 m/s per degree; P16 §9.3.3.2, 14.7%. It can't be
  measured without tracking the bat. Launch angle depends on the bat angle at impact (82.6%, P19 Table 5).

### 9. Grip, wrist and elbow positioning
The front arm extends through the swing, and the wrists release late.
- **Sub-point, grip:** the usual grip; hands sometimes lower for power.
- **Side-on measurable:** elbow angle partly (foreshortened when the arm points at the camera); grip no.
- **CoachMe checks:** `lead_elbow_extension` (inactive).
- **Evidence:**
  - Lead elbow extension: P19 Table 6, +0.098 m/s per degree (95% CI 0.06–0.14); 77.7% together with the
    X-factor and wrist uncocking. P16 §9.3.3.2: 15.1%.
  - P16 §9.4 suggests an optimum, beyond which accuracy suffers.
  - No mean value is published. For comparison: drive 11 ± 16°, pull 27 ± 20° (P16 ch. 5).

### 10. Contact point and bat-face angle
The ball is met under or slightly ahead of the eyes, on the middle of the bat.
- **Side-on measurable:** contact point partly; impact location on the bat no.
- **CoachMe checks:** `contact_out_in_front` (proposed: hands ahead of the front knee).
- **Evidence:**
  - P19 Table 4: impact location (side to side 30.1%, then along the blade) plus bat speed explained 67.6% of
    ball launch speed.
  - P16 §9.3.3.1: **how far the bat was ahead of the front knee at impact** was the best single predictor of
    bat speed in the highest bat-speed trials (57.7%). This is measurable side-on, with the hands as a
    stand-in.

### 11. Timing and power generation
Power comes from bat speed, which depends on the sequence of hips, then shoulders, then arms, then wrists.
- **Sub-point, foot-movement timing:** base set early.
- **Side-on measurable:** partly (wrist speed as a stand-in).
- **CoachMe checks:** none yet.
- **Evidence:** as in points 7, 9 and 10.
  - Bat speed 27.0 ± 2.3 m/s (P19 Table 2).
  - Fastest three trials: international 34.5 m/s launch speed and 72.3 m carry; club 30.0 m/s and 53.6 m
    (Table 3).

### 12. Shot direction and field placement
Straight (long-on, long-off), over mid-wicket (slog) or over extra cover. Choose the side with fewer deep
fielders.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** P19 §4 and P16 §9.4.
  - The flight model's optimum launch angle is 42°.
  - Elite batters hit lower (28.3 ± 14.5°), perhaps to avoid giving catches.
  - P16 §9.5 advises getting the launch angle right before chasing bat speed.

### 13. Shot selection and match situation
End-of-innings acceleration, attacking a bowler, or exploiting a gap. Risky with deep fielders in place.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none direct. The CSID intent dataset (arXiv 2507.11642) shows aggressive vs defensive intent
  can be classified from pose (accuracy about 0.77). This is an idea only, with no licence.

### 14. Common mistakes and dismissal risks
- The head lifting early (skied catch).
- Hitting across the line.
- Off-centre contact (caught in the deep).
- A short stride or no base.
- **Side-on measurable:** partly.
- **CoachMe checks:** `head_still`, `stride` and `balanced_finish` (inactive).
- **Evidence:** off-centre impact lowers ball speed. P19 §1 cites a 6% loss for 2 cm off-centre (Peploe et al.
  2018). Impact location is the top predictor of launch speed (P19 Table 4).

### 15. Variations, drills and famous examples
- **Variations:** lofted straight drive, inside-out over cover, slog-sweep (spin), leg-side slog, and the
  "helicopter".
- **Drills:** placeholders.
- **Examples (to be confirmed):** MS Dhoni and AB de Villiers.
- **Side-on measurable:** no.
- **CoachMe checks:** none.
- **Evidence:** none found.
