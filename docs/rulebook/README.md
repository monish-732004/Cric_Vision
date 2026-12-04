# CoachMe rulebook

One file per shot, every file following the same 15-point framework. The rulebook is the human-readable
source for `coaching/rules.yaml`.

| Shot | File | rules.yaml id | Status in CoachMe |
|---|---|---|---|
| Front-foot drive | [front_foot_drive.md](front_foot_drive.md) | `front_foot_drive` | active (placeholder thresholds) |
| Defensive (forward defensive) | [forward_defensive.md](forward_defensive.md) | `forward_defensive` | active (placeholder thresholds) |
| Flick | [flick.md](flick.md) | `flick` | inactive, awaiting coach |
| Lofted | [lofted.md](lofted.md) | `lofted` | inactive, awaiting coach |
| Down the wicket | [down_the_wicket.md](down_the_wicket.md) | `down_the_wicket` | inactive, awaiting coach |
| Pull | [pull.md](pull.md) | `pull` | inactive, awaiting coach |
| Hook | [hook.md](hook.md) | `hook` | inactive, awaiting coach |
| Square cut | [square_cut.md](square_cut.md) | `square_cut` | inactive, awaiting coach |
| Late cut | [late_cut.md](late_cut.md) | `late_cut` | inactive, awaiting coach |

## The 15 points

1. Definition and objective
2. Ball line and length
3. Ball speed, bounce and movement
4. Stance and initial position (includes head and eyes in the stance)
5. Footwork and movement (includes the trigger or preparatory movement, and foot-movement timing)
6. Head and body positioning (includes head and eyes)
7. Shoulder and hip rotation
8. Bat swing and bat path (includes the backlift)
9. Grip, wrist and elbow positioning (includes grip)
10. Contact point and bat-face angle
11. Timing and power generation (includes foot-movement timing)
12. Shot direction and field placement
13. Shot selection and match situation
14. Common mistakes and dismissal risks
15. Variations, drills and famous examples

Every shot has all 15 points. Where a point barely applies, it says "minor for this shot".

## Fields under each point

- **Side-on measurable (yes / partly / no):** whether CoachMe can measure it from one side-on phone camera,
  with the reason.
  - The camera sees movement along the pitch (towards or away from the bowler) and up and down.
  - It can't see sideways movement (towards or away from the camera).
  - It doesn't track the ball or the bat.
  - Grip and bat face are too small or hidden.
- **CoachMe checks:** check ids in `coaching/rules.yaml`, marked active, inactive or proposed.
- **Evidence:** numbers and references only, pointing to [../research_findings.md](../research_findings.md).

**Camera mode per shot** (2026-11-13): side-on for the defensive, drive, flick, lofted and down the wicket;
front-on for the pull, hook and both cuts. The camera that can measure each point is in
[../camera_modes.md](../camera_modes.md). The pull file also carries a "Camera" field on each point.
  "None found" is stated explicitly.

## What the text is (and isn't)

The descriptions are general coaching knowledge written by an engineer, **to be confirmed by a coach**. They
are not coaching advice yet. Every pass or fail threshold stays a placeholder unless an Evidence line gives a
research number, and even then it is only a suggested starting value awaiting coach approval. Famous examples
are illustrations, also to be confirmed.

Two cross-shot rules come from the research:
- **Delivery type is recorded for every session**, and progress is only ever compared within one delivery type,
  because technique changes between a bowler, a bowling machine and a Sidearm (Peploe, King & Harland 2014).
- **Trigger movement and stride timing** are proposed checks. They have direct evidence for the drive only
  (Taliep 2008), so for the other shots they are listed as "by analogy".
