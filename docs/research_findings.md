# Research findings for CoachMe

Collected on 2026-11-12, updated 2026-11-13 with the Peploe full texts, for the CoachMe shots:
- the 8 classifier shots: defensive, down_the_wicket, flick, hook, late_cut, lofted, pull, square_cut;
- the front-foot drive.

Every number below was read from the source itself unless the source is marked **not read** or **abstract
only**. Numbers are given with their page, section or table. Nothing here is a coaching threshold by itself:
- [rulebook/](rulebook/) cites these findings as "Evidence";
- `coaching/rules.yaml` uses a few as "suggested starting values" that still need coach approval.

Access status:

| Source | Status |
|---|---|
| Taliep 2008 (UCT PhD) | **Read in full** (PDF, 247 pages) |
| Peploe, King & Harland 2014 | **Read in full** (accepted manuscript, 7 pages; `data/papers/`, supplied 2026-11-13) |
| Peploe et al. 2019 (range hitting) | **Read in full** (submitted manuscript, `.docx`, with Tables 1–6; `data/papers/`) |
| Peploe PhD thesis 2016 | **Read** (265 pages; chapters 5, 8 and 9 in full, chapter 7 summary; `data/papers/`) |
| Loughborough batting microsite | Not read (HTTP 404). No longer needed: the 2016 thesis is the work behind it. |
| Olivier et al. 2023 | **Read in full** (Europe PMC full text, CC BY 4.0) |
| Cricket Shot Intent Dataset, arXiv 2507.11642 | **Read** (HTML full text up to section 7) |
| Cricket stroke classification preprint 2026 | **Not read** (preprints.org 403) |
| TU Delft thesis 2025, pose models | **Not read** (repository.tudelft.nl refused the connection) |

For any source marked not read, the numbers in this document came from your notes and are labelled
**unverified**. To verify them, save the PDFs into `data/papers/` and I'll extract them.

---

## 1. Taliep (2008): skilled vs less-skilled batters, front-foot off-drive

**Citation.** Taliep, M. S. (2008). *An investigation into the kinematic, cortical electrical and visual search
strategies of skilled and less-skilled cricket batsmen in response to projected video footage of a
medium-fast bowler.* PhD thesis (Exercise Science), Department of Human Biology, University of Cape Town.
Supervisors: L. John and M. Lambert.
<https://open.uct.ac.za/bitstreams/e18da169-9e2d-45e8-bb99-651d976c3780/download>

**Licence.** The thesis cover page says "the thesis is to be used for private study or non-commercial research
purposes only" and that no information derived from it may be published "without full acknowledgement of the
source". Citing its findings with acknowledgement is fine. Don't reproduce its text or figures in the app.

**Study design.** Chapter 2; page numbers are the thesis's printed numbers.

| Item | Detail |
|---|---|
| Participants | 10 skilled and 10 less-skilled right-handed batters (§2.3.1) |
| Skilled | 1st and 2nd grade senior provincial cricket (§1.3.2, p. 8) |
| Less-skilled | 3rd division senior club cricket, never provincial (§1.3.2) |
| Age (Table 2.2) | 22.2 ± 2.1 vs 22.6 ± 3.2 years. Height 179.1 ± 8.4 vs 173.6 ± 12.2 cm. Mass 80.1 ± 15.6 vs 69.2 ± 10.6 kg. |
| Task | **Shadow** front-foot off-drives (no real ball) to life-size projected video of a medium-fast club bowler. The off-drive was the response to a virtual half volley just outside off stump; 10 half volleys among 30 deliveries. Three correct drives per player were analysed (§2.3.2). |
| Capture | 6 Vicon cameras at 120 Hz, 3D markers (§2.3.3). The head marker was on the helmet (§2.5.11). |
| Statistics | Linear mixed-effects models. P < 0.05 significant; 0.05–0.1 reported as a "tendency" (§2.3.16). |
| "Centre base point" | Midpoint between the back (right) toe and the front (left) heel along the pitch (§2.3.10) |

**Results.** "S" = skilled, "LS" = less-skilled, mean ± SD.

| Finding | Numbers | Where | Applies to our shots |
|---|---|---|---|
| Correct response (identified the half volley) | S 90 ± 12% vs LS 72 ± 18%, P = 0.017 | Table 2.2, §2.4.1 | Drive (shot selection) |
| **Trigger (preparatory) movement before ball release** | **70% of S vs 20% of LS.** 71% of triggers moved the back foot back and across towards off stump. | §2.4.3 (p. 35), §2.5.3 | Drive (direct). Defensive and other front-foot shots by analogy. |
| Head forward of base, stance | S 155 ± 65 mm vs LS 90 ± 62 mm, P = 0.017 | Table 2.4 | Drive |
| Head forward of base, ball release | 199 ± 70 vs 127 ± 97 mm, P = 0.068 (tendency) | Table 2.4 | Drive |
| Head forward of base, top of backlift | 207 ± 88 vs 130 ± 68 mm, P = 0.049 | Table 2.4 | Drive |
| **Head forward of base at predicted contact** | **304 ± 59 vs 193 ± 102 mm, P = 0.003** | Table 2.4, §2.4.7 | Drive (direct). Defensive and flick by analogy. |
| Head forward of base, follow-through | 311 ± 95 vs 223 ± 132 mm, P = 0.086 (tendency) | Table 2.4 | Drive |
| Whole-body centre of mass at contact | 236 ± 54 vs 199 ± 51 mm, P = 0.080 (tendency) | Table 2.4 | Drive |
| Head tracks centre of mass | Regression slopes S 0.9–1.0 vs LS 0.6–0.9. "Coaches can use the head as a good approximation" of the centre of mass along the pitch. | Table 2.6, §2.5.9 | Drive; supports head-based checks |
| Front shoulder ahead of front toe, stance | 78 ± 55 vs 27 ± 72 mm, P = 0.065 (tendency) | Table 2.3 | Drive |
| Hip angle at contact (transverse plane) | 35 ± 8° vs 45 ± 14°, P = 0.071. Less-skilled batters had more open hips (tendency). | Table 2.5 | Drive |
| Shoulder angle at contact | 47 ± 9° vs 48 ± 17°, P = 0.766 (no difference) | Table 2.5 | Drive |
| Backlift "bat angle out" (maximum) | 26 ± 16° vs 27 ± 13°, P = 0.71 (no difference). Lifting towards 2nd slip is normal for skilled batters. | Table 2.5, §2.5.3 | Drive |
| **Stride onset after ball release** | S 0.24 ± 0.10 s vs LS 0.16 ± 0.15 s, P = 0.101 (**not significant**, n = 19) | §2.4.6 | Drive |
| Stride length (toe to toe) | 910 ± 30 vs 890 ± 320 mm, P = 0.65 (no difference) | §2.4.6 | Drive |
| Maximum bat speed | 10.7 ± 2.7 vs 11.5 ± 3.1 m/s, P = 0.702 (no difference). It peaks about 0.02 s before contact in both groups. | §2.4.8, Fig 2.10 | Drive |
| Follow-through | All S and 70% of LS used a "checked" follow-through; both styles are coached as correct. | §2.4.9, §2.5.8 | Drive |

**Other chapters (perception, not technique).** These are only relevant to point 3 of the framework.
- Skilled batters detected slower balls more often: 83.0% vs 69.5%, P = 0.018.
- Their P300 latency to swing was shorter: in-swing 452 vs 520 ms (P < 0.001); out-swing 413 vs 465 ms
  (P = 0.014). Source: abstract, p. xv.

**Limitations.** These are stated in §2.5.11 and noted by me.
- Shadow strokes to video, not real balls; the authors say this lacks ecological validity.
- Joint centres were estimated from skin markers, and the head marker was on the helmet.
- Small groups of 10 per group, right-handers only, and one shot.
- Measurements are 3D in millimetres. CoachMe works in 2D torso lengths, so no value transfers directly
  without calibration.

### Rough torso-length equivalent of the head-forward values

**Approximate, from shadow strokes. Only a suggested starting value; real thresholds will come from our own
rated clips.**

CoachMe's unit is the torso length: the distance from mid-shoulder to mid-hip, measured in 2D. Standard
anthropometric ratios put the shoulder (acromion) at 0.818 × height and the hip (greater trochanter) at
0.530 × height (Winter, *Biomechanics and Motor Control of Human Movement*, 4th ed., 2009, segment-length
figure). That gives a torso length of about **0.288 × height**.

| Group | Mean height (Table 2.2) | Torso ≈ 0.288 × height | Head forward of base at contact (Table 2.4) | ≈ Torso lengths |
|---|---|---|---|---|
| Skilled | 179.1 cm | 516 mm | 304 ± 59 mm | **0.59 ± 0.11** |
| Less-skilled | 173.6 cm | 500 mm | 193 ± 102 mm | **0.39 ± 0.20** |

**Why it's rough:**
- **Ratio.** Real ratios vary by person (about 0.27–0.30 × height, so ±5% on the result).
- **Head point.** Taliep's head point is a helmet marker. CoachMe uses the MediaPipe nose, which sits further
  towards the bowler when the batter looks down the pitch, so CoachMe values may read somewhat higher.
- **Torso length.** CoachMe's torso length is a clip median of landmark positions, not joint centres.
- **Shadow strokes.** These had no ball, and the batters were provincial and club players.

**Where it's used:** `rules.yaml` → `front_foot_drive.proposed_checks.head_forward_of_base.suggested_start`
(not scored; awaiting a coach). The same ratio, applied to the Peploe 2016 participants (1.80 m → torso
≈ 0.52 m), converts the Peploe values marked "≈ torso" below.

## 2. Peploe, King & Harland (2014): delivery method changes technique (front-foot drive)

**Citation.** Peploe, C., King, M., & Harland, A. (2014). The effects of different delivery methods on the
movement kinematics of elite cricket batsmen in repeated front foot drives. *Procedia Engineering*, 72,
220–225. <https://doi.org/10.1016/j.proeng.2014.06.039>. Repository record: <https://hdl.handle.net/2134/19491>.
**Licence:** CC BY-NC-ND 3.0. Cite the numbers; don't copy text or figures. Read in full from the accepted
manuscript in `data/papers/`.

| Item | Detail |
|---|---|
| Participants | 10 male elite batters from England performance squads (1 full international, 3 Lions, 6 under-19), 20.8 ± 2.2 years, 1.80 ± 0.04 m, 80.1 ± 7.8 kg (§2.1) |
| Capture | 18 Vicon cameras at 250 Hz plus high-speed video, 46 body markers, ball tracked (§2.2–2.3) |
| Task | Front-foot drives straight back past the bowler: 12 against a bowling machine; Sidearm known length (10) and unknown length (20); 20 balls from fast bowlers (§2.3) |
| Usable trials per player | Machine 10.1, Sidearm known 4.1, unknown 4.0, bowler 3.6 (§2.7) |

**Results** (mean ± SD; BM = bowling machine, SA = Sidearm, B = bowler). Times are measured relative to
impact, which CoachMe can also do from the clip alone.

| Variable | BM | SA known | SA unknown | B | Where |
|---|---|---|---|---|---|
| Ball speed (mph) | 82.0 ± 1.2 | 63.4 ± 0.7 | 63.9 ± 1.1 | 77.1 ± 1.0 | §3.1, p < 0.001 |
| Release to impact (s) | 0.497 ± 0.011 | 0.600 ± 0.007 | 0.601 ± 0.014 | 0.536 ± 0.015 | §3.1, p < 0.001 |
| **Stride start, before impact (s)** | **0.399 ± 0.062** | 0.450 ± 0.053 | 0.450 ± 0.049 | **0.383 ± 0.073** | §3.2: SA earlier than B, p < 0.05 |
| **Stride end, before impact (s)** | 0.065 ± 0.034 | 0.086 ± 0.045 | 0.094 (SD printed as 0.0037) | 0.070 ± 0.030 | §3.2: SA earlier than BM, p < 0.05 |
| Movement initiation after release (s) | 0.050 ± 0.078 | 0.133 ± 0.065 | 0.136 ± 0.060 | 0.102 ± 0.052 | §3.3: BM earliest, p < 0.001 |
| Bat angle at backswing start (°) | −112.4 ± 29 | −106.6 ± 26.3 | −106.4 ± 25.9 | −103.0 ± 24.8 | §3.4: BM higher, p < 0.001 |
| Centre of mass forward travel (m) | 0.276 ± 0.08 | 0.328 ± 0.092 | 0.294 ± 0.069 | 0.220 ± 0.075 | §3.4: SA > B, p < 0.001 |
| Peak bat speed (m/s) | 18.9 ± 1.3 | 20.2 ± 1.4 | 20.8 ± 1.32 | 20.4 ± 1.8 | §3.4: BM lower, p < 0.01 |

- **Bounce timing.** Bounce as a percentage of flight time was the same for every method (83.6–85.2%), so the
  length was comparable.
- **Applies to:**
  - the drive (direct): stride timing, delivery-type effect;
  - every shot by analogy: why CoachMe never compares delivery types.

## 3. Peploe et al. (2019): what produces bat speed in power hitting

**Citation.** Peploe, C., McErlain-Naylor, S. A., Harland, A. R., & King, M. A. (2019). Relationships
between technique and bat speed, post-impact ball speed, and carry distance during a range hitting task in
cricket. *Human Movement Science*, 63, 34–44. <https://doi.org/10.1016/j.humov.2018.11.004>.
**Licence:** CC BY-NC-ND. Read in full from the submitted manuscript in `data/papers/`. The table numbers below
are the manuscript's, and the published version may differ slightly.

| Item | Detail |
|---|---|
| Participants | 20 male batters (3 international, 9 county incl. 6 England U19, 5 premiership club, 3 club), 22.5 ± 3.1 years, 1.82 ± 0.04 m, 80.0 ± 7.8 kg (§2.1) |
| Task | 14 ± 4 shots each against a BOLA bowling machine (release 32.3 m/s, full length), hitting for maximum carry straight back over the machine; 239 trials hit forwards (§2.1) |
| Capture | 18 Vicon cameras at 250 Hz, 46 body markers, ball tracked (§2) |

**Results.**

| Finding | Numbers | Where |
|---|---|---|
| Carry distance, all trials | 3.5–101.5 m, mean 52.1 ± 19.6 m | §3 |
| Launch angle, central impacts | 28.3 ± 14.5°; the flight model's optimum is 42° | Table 2, §4 |
| Bat speed (maximum / at impact) | 27.0 ± 2.3 / 26.8 ± 2.3 m/s | Table 2 |
| **Ball launch speed** | Impact location side to side (30.1%) + bat speed at impact + impact along the blade = **67.6%**. Centre-of-bat impacts matter most (43.1% together). | Table 4 |
| Launch angle | Bat angle at impact explained 82.6% (central impacts) | Table 5 |
| **Maximum bat speed** | **X-factor at the start of the downswing** (28.0%) + **lead elbow extension** + **wrist uncocking** = **77.7%** | Table 6 |
| Slopes (model 3) | X-factor +0.147 m/s per degree (95% CI 0.09–0.21); lead elbow extension +0.098 m/s per degree (0.06–0.14); wrist uncocking +0.087 m/s per degree (0.04–0.13) | Table 6 |
| Maximum X-factor | **25 ± 6°**, similar to baseball and tennis, much lower than golf | §4 |
| Lower body | No lower-body variable entered the bat-speed model | §4 |
| By standard | Fastest three trials: international 72.3 ± 15.8 m carry and 34.5 ± 1.7 m/s launch speed; club 53.6 ± 15.5 m and 30.0 ± 1.6 m/s | Table 3 |

- **No mean values** are given for lead elbow extension or wrist uncocking. The paper reports which variables
  matter and their slopes, not what "good" looks like.
- **Applies to:** lofted (direct, closest match: straight hits over the bowler), and the drive by analogy for bat
  speed only. **Leg-side slogs were not studied.**

## 4. Peploe PhD thesis (2016): forward drive and pull, delivery methods, range hitting

**Citation.** Peploe, C. (2016). *The kinematics of batting against fast bowling in cricket.* Doctoral thesis,
Loughborough University. <https://hdl.handle.net/2134/22336>. **Licence:** CC BY-NC-ND 4.0. Section numbers are
the thesis's own.

**Study.**
- 31 batters, Vicon at 250 Hz, real balls, in a training environment.
- Chapter 5 describes **29 batters' forward drives and 27 batters' pulls against a bowling machine**. All data
  is mirrored to a right-hander.
- Chapter 8 compares delivery methods, chapter 9 is range hitting (the source of the 2019 paper), and chapter 7
  is movement variability.
- The Loughborough batting microsite (404) is no longer needed: this thesis is the work behind it.

### 4a. Forward drive (ch. 5.2, bowling machine, 276 trials)

| Finding | Numbers | Where | Side-on? |
|---|---|---|---|
| Delivery | 79.0 ± 4.2 mph; bounce 0.080 ± 0.024 s before impact; ball 0.247 m outside middle stump, 0.406 m high | §5.2.1 | no |
| **Stride timing** | Starts 0.132 ± 0.058 s after release, lasts 0.357 ± 0.067 s, ends **0.058 ± 0.050 s before impact** (so starts ≈ 0.415 s before impact) | §5.2.2 | yes (`stride_onset_to_contact`, `stride_land_to_contact`) |
| **Downswing** | Starts **0.186 ± 0.032 s** before impact; very consistent across players | §5.2.2 | yes (`downswing_duration`) |
| Stance width | 0.519 ± 0.082 m = 170 ± 36% of shoulder width (wider than the coaching manuals) | §5.2.3 | partly |
| **Trigger movement** | **15 of 29** used one, in 6 patterns (5 both feet back and across, 4 back foot back and across then press, 4 back foot forward first, 1 forward press, 1 back foot only) | §5.2.3 | partly (`trigger_movement`) |
| Weight at release | Centre of mass at 63 ± 9% of the way from back to front foot; thorax flexed −40 ± 8° | §5.2.3 | partly |
| Knees in stance | Front 142 ± 9°, back 147 ± 10° | §5.2.3 | yes |
| Backswing | Bat −149 ± 13° at the top; looped path (towards off then straightening); levered, with hands close to the body | §5.2.4 | partly |
| **Stride** | **0.396 ± 0.125 m** (≈ 0.76 torso); base 0.867 ± 0.114 m; centre of mass 0.241 m forward | §5.2.5 | yes (`stride_length`) |
| Longer stride to wider balls | r = 0.433 | §5.2.9 Q4 | partly |
| **Head and knee at impact** | Eyes 0.081 ± 0.123 m and front knee 0.078 ± 0.043 m behind the front foot, so **head level with the knee** on average. The head moves 0.027 m forward between foot-down and impact. | §5.2.6 | yes (`head_over_front_knee` ≈ 0) |
| **Knees at impact** | Front 152 ± 14°, back 152 ± 15° | §5.2.6 | yes (`front_knee_angle`) |
| **Front elbow** | Extends 11 ± 16° in the downswing to **124 ± 17°** at impact | §5.2.6 | partly (`lead_elbow_angle`) |
| Rotation | Z-factor peaks at 15 ± 7° about 0.089 s before impact; 6 ± 8° at impact | §5.2.6 | no (front-on) |
| Kinetic chain | Proximal-to-distal peaking (centre of mass, pelvis, thorax, back arm, bat); bat 19.16 ± 1.75 m/s | Table 5.1 | no |
| Follow-through | 31 of 276 full, the rest checked. Full follow-throughs went with wider balls (r = −0.524) and faster bats (20.94 vs 18.94 m/s). | §5.2.7, §5.2.9 Q6 | yes |
| Stride and bounce | Foot-down is coupled to ball bounce (mean gap 0.023 ± 0.056 s) more than to the downswing | §5.2.9 Q2 | no (needs bounce) |

### 4b. Pull (ch. 5.3, bowling machine, 264 trials): the first direct pull evidence

| Finding | Numbers | Where | Side-on? |
|---|---|---|---|
| Delivery | 77.9 ± 3.6 mph; bounced at 45.5% of flight; ball **1.334 ± 0.196 m high**, 0.332 m outside middle stump at impact | §5.3.1 | no |
| Timing | Backswing starts 0.156 ± 0.072 s after release, later than the drive; **downswing 0.208 ± 0.029 s** before impact | §5.3.2 | yes |
| **Trigger** | **18 of 27** (7 forward press, 5 back then press, 4 both feet back and across, 1 back foot forward then press, 1 back foot back only) | §5.3.3 | partly |
| Head at release | Eyes 0.058 ± 0.069 m outside middle stump | §5.3.3 | no (front-on) |
| Backswing | Higher than for the drive: bat centre of mass 1.371 vs 1.128 m, p < 0.001. Hands move up and back (0.212 m up, 0.166 m back). Very open face. | §5.3.4, §5.3.9 Q4 | partly |
| **Foot movement** | **Only 16 of 27 moved the back foot back** (13 back then swivel, 2 back, 1 back and jump). 6 swivelled without moving back, 4 stood still, 1 stepped forward. | §5.3.5 | partly (`back_foot_travel`) |
| **Head travel** | From the start of weight transfer to impact, the head moved **0.289 ± 0.102 m back** (≈ 0.56 torso) and **0.162 ± 0.090 m up**; centre of mass 0.160 ± 0.073 m back | §5.3.5 | yes (`head_forward_travel`) |
| Trunk | From −37 ± 9° (flexed) to +4 ± 7° (upright) | §5.3.5 | partly |
| Rotation | Z-factor maximum 10 ± 5° (0.163 s before impact), −9 ± 7° at impact; X-factor maximum 13 ± 10° | §5.3.6 | no (front-on) |
| **Elbows at impact** | Front 140 ± 21° (extended 27 ± 20°), back 127 ± 17° (extended 72 ± 19°) | §5.3.6 | partly |
| **Knees at impact** | Front 165 ± 13°, back 151 ± 13° | §5.3.6 | yes |
| **Weight at impact** | Centre of mass at 41% from back to front foot; eyes 0.288 ± 0.110 m behind the front foot. This goes against the manuals' "weight forward" (Woolmer 2008; ECB 2009). | §5.3.6 | yes |
| **Contact vs head** | Bat 0.588 ± 0.110 m in front of the eyes and **0.286 ± 0.131 m outside the line of the head**. This goes against the manuals' "hit near the line of the head". | §5.3.6 | front of: yes; outside the line: front-on |
| Kinetic chain | Little evidence of proximal-to-distal sequencing, unlike the drive; bat 21.71 ± 2.01 m/s, faster than the drive | Table 5.2, §5.3.9 Q6 | no |
| Follow-through | Most swivelled on the back foot | §5.3.7 | partly |

**Applies to:** pull (direct). Hook by analogy only: the hook is a higher ball and was not studied.

### 4c. Delivery method (ch. 8): drive and pull

**Drive (§8.4.1).**
- Against bowlers: shorter stride, less forward head and centre-of-mass travel, and a trend to less front-elbow
  extension against the machine.
- Against the machine and Sidearm with a known length: more forward lean at impact.

**Pull (§8.4.2).**
- Against the Sidearm, the centre of mass starts moving back earlier.
- Against the machine and Sidearm, batters were higher at release, raised the bat higher and with more wrist
  cock at the top of the backswing, moved the head and centre of mass further back (Sidearm), and extended both
  elbows more.
- Against bowlers, batters stayed more flexed forward, ready for a full ball.

**Conclusion (§8.5).**
- Batters use fundamentally different techniques against each method.
- Don't over-use the machine.
- The Sidearm is closer to a bowler but slower.

This confirms CoachMe's rule: **compare progress only within one delivery type**.

### 4d. Range hitting (ch. 9) and variability (ch. 7)

**Range hitting (ch. 9).** The same data as the 2019 paper, with one extra side-on-relevant finding:
- **How far the bat was ahead of the front knee at impact** was the best single predictor of bat speed in the
  highest bat-speed trials: **57.7%**, +5.9 m/s per metre.
- Together with the pelvis angle and bat angle at the top of the backswing and the centre of mass's forward
  travel, it explained 87.0% (Table 9.5).
- In the highest ball-speed trials: maximum Z-factor 41.6%, front elbow extension 15.1%, wrist uncocking 14.7%;
  71.4% together (Table 9.6).
- The thesis suggests an optimum amount of elbow extension and wrist uncocking, beyond which accuracy drops (§9.4).
- Coaching order: get the launch angle right first (near 42°), then the bat speed (§9.4–9.5).

**Variability (ch. 7, from the abstract and chapter summary).** The start of the downswing is the least
variable event, and most variation happens during the downswing.

## 5. Olivier et al. (2023): fast bowlers, left- vs right-handed (for the future bowling module)

**Citation.** Olivier, B., Boulle, N., Jacobs, J., Obiora, O. L., MacMillan, C., Liebenberg, J., &
McErlain-Naylor, S. (2023). Kinematic differences between left- and right-handed cricket fast bowlers during
the bowling action. *South African Journal of Sports Medicine*, 35(1).
<https://doi.org/10.17159/2078-516x/2023/v35i1a15144>, <https://pmc.ncbi.nlm.nih.gov/articles/PMC10798611>.
Licence: **CC BY 4.0**, so commercial use is allowed with attribution.

**What it studied.** It compares left- and right-handed bowlers. It isn't a general fast-bowling norms paper.

| Item | Detail |
|---|---|
| Participants | 26 schoolboy fast bowlers (6 left-, 20 right-handed), aged 15.4 ± 0.9 years, 178.8 ± 5.2 cm, 71.6 ± 8.1 kg |
| Capture | Xsens inertial sensors, 17 sensors at 240 Hz, in school nets |
| Back-foot contact (Table 1) | Left-handers shorter: median 0.153 s (IQR 0.148–0.158) vs 0.177 s (0.170–0.223), p = 0.036 |
| Front-foot contact | 0.115 vs 0.112 s, no difference |
| Total movement | 0.512 vs 0.560 s, no difference |
| Trunk side flexion | Left-handers had more from 49–56% of the movement (ball release at 54%), peak difference 9.8°, p = 0.037. The authors link more side flexion with low-back injury risk in other studies. |
| Sagittal-plane angles | No difference, including the front knee |

**Applies to:** no batting shot. Keep it for the bowling module.

## 6. Cricket Shot Intent Dataset, arXiv 2507.11642: an idea only

**Citation.** Jaiswal, A., & Srivastava, N. (2025). *Posture-Driven Action Intent Inference for Playing Style
and Fatigue Assessment.* arXiv:2507.11642 (IIT Kanpur). The title differs from "Cricket Shot Intent Dataset";
the dataset inside is called CSID.

| Item | Detail |
|---|---|
| Clips | About 2,611 shot clips (Table 1: high-energy 1,235, low-energy 1,376) from YouTube match footage, in 11 folders |
| Labels | "High energy" (aggressive) vs "low energy" (defensive), judged by eye from bat speed. Ambiguous clips were dropped. |
| Pose | MediaPipe Pose with a YOLO person detector |
| Results | 1D CNN accuracy 0.77 ± 0.07 and F1 0.77; 2s-AGCN accuracy 0.78 ± 0.10 (Table 2) |
| Split | Leave-pair-out over the 11 folders, so it is grouped, not a random clip split. Folders sometimes merge several matches. |
| Licence | The paper says the pose CSVs are released, but gives no data licence or link. Treat it as no permission. |

**Applies to:** an idea for framework points 11 and 13 (aggressive vs defensive intent), for example a future
"was that a controlled shot?" signal. It contains no technique evidence for any check.

## 7. Cricket stroke classification preprint (2026): not read

<https://www.preprints.org/manuscript/202604.1970> returned 403, so I couldn't check whether they split by
video.

For comparison, our own numbers:
- **Frozen model:** 68.0% ± 1.5 test accuracy and macro F1 0.625 on 8 CricShot10k classes. The split is
  grouped by source video ([final_results.md](final_results.md)).
- **Leak check:** when we compared a leaky clip-level split with the grouped split on the earlier pose model,
  the gap was about 3 points (val 45.0% vs 41.7%, test 42.2% vs 40.6%; experiments.md runs 0–1).
- **What to look for in the preprint:** one sentence saying the split was by match or video, not by clip. If
  the split is random, near-duplicate clips from the same match would appear in both training and testing.
- **CricShot10k's own 89%:** this is on 15 classes with batter crop and segmentation, so it isn't directly
  comparable either.

## 8. TU Delft thesis (2025): pose models for cricket (not read)

<https://repository.tudelft.nl/file/File_2e18a0e5-6503-41b6-858f-605041858459> refused the connection.

**Unverified, from your notes:**
- MediaPipe about 0.50 OKS vs HRNet about 0.65 overall.
- About 0.25 vs 0.55 for occluded joints.

If correct, this supports testing a stronger pose model on joints hidden by the bat, pads or netting. The plan
is in [pose_model_plan.md](pose_model_plan.md).

---

## Coverage table: research evidence × 15-point framework

Updated 2026-11-13 after reading Peploe 2014, Peploe et al. 2019 and the Peploe 2016 thesis in full.

Key:
- **●** direct evidence for this shot (a source studied this shot);
- **◐** by analogy only (evidence from a similar shot: drive → defensive and flick, pull → hook);
- **·** no evidence found.

Numbers and references are in sections 1–4 above, in the rulebook files and in `rules.yaml` evidence lines.

| Point | Drive | Defensive | Flick | Lofted | Down the wicket | Pull | Hook | Square cut | Late cut |
|---|---|---|---|---|---|---|---|---|---|
| 1 Definition and objective | · | · | · | · | · | · | · | · | · |
| 2 Ball line and length | ● T, P16 | · | · | ● P19 | · | ● P16 | ◐ | · | · |
| 3 Ball speed, bounce, movement | ● P14, P16 | ◐ | ◐ | ◐ | ◐ | ● P16 | ◐ | ◐ | ◐ |
| 4 Stance and initial position | ● T, P16 | ◐ | ◐ | · | · | ● P16 | ◐ | · | · |
| 5 Footwork and movement | ● T, P14, P16 | ◐ | ◐ | ● P16 | · | ● P16 | ◐ | · | · |
| 6 Head and body positioning | ● T, P16 | ◐ | ◐ | ◐ | · | ● P16 | ◐ | · | · |
| 7 Shoulder and hip rotation | ● T, P16 | · | · | ● P19, P16 | · | ● P16 | ◐ | · | · |
| 8 Bat swing and bat path | ● T, P14, P16 | · | · | ● P19, P16 | · | ● P16 | ◐ | · | · |
| 9 Grip, wrist, elbow | ● P16 | · | · | ● P19, P16 | · | ● P16 | ◐ | · | · |
| 10 Contact point, bat face | ● P16 | · | · | ● P19, P16 | · | ● P16 | ◐ | · | · |
| 11 Timing and power | ● T, P14, P16 | ◐ | ◐ | ● P19, P16 | · | ● P16 | ◐ | · | · |
| 12 Direction and field | · | · | · | ● P19 | · | · | · | · | · |
| 13 Shot selection | ● T | · | · | · | · | · | · | · | · |
| 14 Common mistakes | ● T | ◐ | ◐ | ● P19 | · | · | · | · | · |
| 15 Variations, drills, examples | ● T, P16 | · | · | · | · | ● P16 | · | · | · |

Sources: T = Taliep 2008; P14 = Peploe, King & Harland 2014; P16 = Peploe 2016 thesis; P19 = Peploe et al. 2019.

**What changed since 2026-11-12:**
- **Pull:** from no evidence to direct evidence on points 2–11 and 15.
- **Hook:** now by analogy from the pull.
- **Drive:** gained points 9 and 10, plus values in seconds and degrees that CoachMe can use without
  conversion.
- **Lofted:** now has slopes, a 25 ± 6° X-factor and a side-on proxy (contact ahead of the front knee).
  - Point 12 is ● because the 2019 paper gives the launch-angle optimum (42°) for clearing the field.
  - Point 14 is ● because off-centre impacts cost ball speed.
- **Every point-3 entry:** the chapter 8 delivery-method effects now cover the pull as well as the drive.

### Biggest gaps

- **Square cut and late cut.** Still nothing. The thesis covers only the drive and the pull. The cuts can't be told
  apart in UJ AQA, and "back and across" needs the front-on camera ([camera_modes.md](camera_modes.md)).
- **Down the wicket.** Still nothing on advancing to spin, and our CricShot10k label of that name doesn't match
  the coaching shot.
- **Hook.** Only by analogy from the pull. A hook is a higher ball and is often played with more rotation, so the
  pull numbers may not transfer.
- **Flick and defensive.** Still only by analogy from the drive. Peploe's literature review mentions a
  forward-defensive study (Cork et al. 2010, thesis Fig. 2.5) that could be the next source for the defensive.
- **Pull: two coaching-manual rules aren't what elite batters did.**
  - Only 16 of 27 stepped back.
  - Contact was 0.29 m outside the line of the head on average.

  This is evidence about what elite batters do against a machine, not proof that the manuals are wrong. **A coach
  must decide** whether `back_foot_back` and `head_inside_line` stay as checks.
- **Bowling machine bias.** Almost every Peploe number is against a bowling machine, which changes technique
  (ch. 8). Values for "against a bowler" exist only for the drive's timing and some kinematics.
- **Elite and adult only.** Taliep: provincial vs club. Peploe: mostly international, county and U19. No junior or
  recreational norms.
- **Point 12 (direction)** for every shot except lofted, and **point 13 (shot selection)** for every shot except
  the drive. These are coaching knowledge, not research.
- **Units.** The mm and m values are converted to torso lengths with a population ratio (§1, "Rough
  torso-length equivalent"). Only the timing values (seconds) and joint angles (degrees) carry over without
  conversion. Even angles are 2D projections in CoachMe.
