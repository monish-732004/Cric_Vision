# Proposed metrics for the inactive shots

Status (2026-11-13):
- **Side-on metrics** are implemented in `coaching/metrics.py` → `compute_proposed()`, with unit tests on
  synthetic landmarks (`tests/coaching/test_proposed_metrics.py`).
- **Front-on metrics** are **not built** (see [camera_modes.md](camera_modes.md)).
- **All 7 shots stay inactive.**

The proposed metrics live in `PROPOSED_UNITS`, separate from `UNITS`. Reports, weekly summaries and progress
charts only show `UNITS`, so players never see a proposed metric. To activate a shot:
1. a coach approves its checks, ranges, messages and drills;
2. its metrics move from `PROPOSED_UNITS` into `UNITS`, and are called from `compute()`;
3. its camera mode must be implemented (`rules.py` refuses otherwise);
4. back-foot shots also need back-foot phase detection and a guard rule (below).

## The metrics

All side-on metrics use the existing world frame:
- 2D, torso lengths, y up, +x towards the bowler;
- angles in degrees, times in seconds.

| Metric | What it measures | Camera | Status | Evidence for a value |
|---|---|---|---|---|
| `trigger_movement` | Largest along-the-pitch ankle movement before the backlift or stride (preparatory step) | side (back/forward part only) | implemented | Taliep 2008 §2.4.3: 70% vs 20%. Peploe 2016 §5.2.3/§5.3.3: 15/29 (drive), 18/27 (pull) |
| `stride_onset_to_contact` | Stride start → contact, s | side | implemented | Peploe 2014 §3.2: 0.38–0.45 s by delivery |
| `stride_land_to_contact` | Front foot down → contact, s | side | implemented | Peploe 2014 §3.2: 0.065–0.094 s; Peploe 2016 §5.2.2: 0.058 s |
| `downswing_duration` | Top of backlift → contact, s | side | implemented | Peploe 2016: drive 0.186 ± 0.032 s, pull 0.208 ± 0.029 s |
| `head_forward_of_base` | Nose vs midpoint of back toe and front heel at contact | side | implemented | Taliep 2008 Table 2.4 (≈ 0.59 torso, rough conversion) |
| `head_forward_travel` | Nose x change, backlift start → contact (< 0 = back) | side | implemented | Peploe 2016 §5.3.5: pull −0.289 m (≈ −0.56 torso) |
| `back_foot_travel` | How far the back ankle moved back towards the stumps | side | implemented | Peploe 2016 §5.3.5: only 16/27 elite pulls stepped back |
| `head_over_back_foot` | Nose vs back ankle at contact | side | implemented | none |
| `lead_elbow_angle` | Front elbow angle at contact | side (foreshortened when the arm points at the camera) | implemented | Peploe 2016: drive 124 ± 17°, pull 140 ± 21° |
| `lead_elbow_extension` | Elbow angle at contact − smallest angle in the downswing | side (same caveat) | implemented | Peploe et al. 2019 Table 6 (slope only); Peploe 2016: drive 11 ± 16°, pull 27 ± 20° |
| `hands_ahead_of_front_knee` | Mean wrist vs front knee at contact (bat stand-in) | side | implemented | Peploe 2016 §9.3.3.1: best single predictor of bat speed (57.7%), no target |
| `advance_distance` | Mid-hip forward travel, stance → contact | side (batter must stay in frame) | implemented | none |
| `contact_behind_body` | Front wrist vs back hip at contact | side | implemented | none |
| `head_lateral_offset` | Head inside / on / outside the line of the ball | **front** | not built | Peploe 2016 §5.3.6: elite pulls hit 0.286 m outside the head line |
| `back_foot_across` | Sideways travel of the back foot towards off | **front** | not built | none |
| `hip_shoulder_separation` | Pelvis–shoulder rotation difference (X-/Z-factor) | **front** (or 3D) | not built | Peploe 2019: max 25 ± 6° (range hitting); Peploe 2016: drive max 15 ± 7°, pull 10 ± 5° |
| `contact_width` | Hands' sideways distance from the body at contact | **front** | not built | none |
| wrist uncocking | Bat–forearm angle change | **neither** (needs the bat tracked) | not planned | Peploe 2019 Table 6 |

## Per inactive shot

Some checks are listed as "proposed". Those are listed in `rules.yaml` → `proposed_checks` and aren't scored.

| Shot (camera mode) | Side-on metrics it needs (implemented) | Front-on metrics it needs (not built) | Other blockers |
|---|---|---|---|
| **Flick** (side) | `head_over_front_knee`, `head_vertical_movement`, `front_knee_angle`, `finish_balance` (all existing) | across-the-line footwork (`back_foot_across`-style for the front foot); head falling over | Coach ranges |
| **Lofted** (side) | `lead_elbow_extension`, `stride_length`, `head_vertical_movement`, `finish_balance`; proposed `hands_ahead_of_front_knee` | `hip_shoulder_separation` (the check stays front-on only) | Coach ranges |
| **Down the wicket** (side) | `advance_distance`, `head_vertical_movement`, `head_over_front_knee`, `finish_balance` | none | Wider framing (8–10 m). Phase detection may confuse the advance with a stride. |
| **Pull** (front) | `back_foot_travel`, `head_vertical_movement`, `finish_balance`; proposed `trigger_movement`, `head_forward_travel`, `front_knee_angle`, `lead_elbow_angle`, `downswing_duration` | `head_lateral_offset`, `hip_shoulder_separation` | Front-on world frame; back-foot phases; guard rule (today "no stride" rejects every back-foot clip) |
| **Hook** (front) | same as the pull | same as the pull | same as the pull, plus helmets and supervised sessions |
| **Square cut** (front) | `back_foot_travel` (back part), `head_over_back_foot`, `lead_elbow_angle`, `head_vertical_movement`, `finish_balance` | `back_foot_across`, `contact_width` | same as the pull |
| **Late cut** (front) | `back_foot_travel`, `contact_behind_body`, `head_over_back_foot`, `head_vertical_movement`, `finish_balance` | `back_foot_across` | same as the pull |

The drive and the defensive (active, side-on) also have new proposed checks using the timing metrics:
`stride_onset_to_contact`, `stride_land_to_contact`, `downswing_duration`, `lead_elbow_angle`,
`head_forward_of_base` and `trigger_movement`. They are listed in `rules.yaml`, not scored.

## Tests (synthetic landmarks)

`tests/coaching/test_proposed_metrics.py`. Each case builds a stick figure with known geometry and checks the
value:

| Case | Expected |
|---|---|
| Base clip | Known values: head forward of base −0.30, head over back foot 0.35, hands vs knee −0.20, contact vs back hip 0.30; no trigger, no back-foot travel, no advance |
| Elbow | Angle and extension match the analytic geometry |
| Trigger | Back foot 0.2 torso back before the backlift reads 0.20 |
| Back-foot shot | Back foot 0.5 back, head 0.3 back |
| Advance | Whole body 0.5 forward |
| Mirrored clip | Same values |
| Left-hander | Uses the other side of the body |
| Missing heels and toes | `head_forward_of_base` gives None with a reason |
| No stride | No stride timing |
| Separation | Proposed metrics never leak into the player-facing `UNITS` |

What the tests don't show: whether these definitions agree with a coach's eye on real phone clips. That needs
the rated clips in [data_collection.md](data_collection.md).
