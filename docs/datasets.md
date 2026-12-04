# Datasets and licences

Audit date: 2026-11-12. This is an engineering summary of what each dataset's own files say. It is not legal
advice: get a lawyer's opinion before charging money for anything built on these datasets.

## What we can sell (summary)

| Part | Status | Before a paid launch |
|---|---|---|
| **Coaching engine**: pose (MediaPipe, Apache 2.0), phases, metrics, guard, rules, reports, tracking and the CoachMe app | **Clean.** It uses no dataset: rules and thresholds are hand-written placeholders, and research is cited only as references. | Nothing dataset-related. The coach-set thresholds and drills just need to be your own or licensed. |
| **Shot recogniser** (`models/exp18_centre_crop`, the "did you mean…?" hint) | **Non-commercial.** Trained on CricShot10k ("solely for non-commercial research"). | Get written permission from the CricShot10k authors, or retrain on our own footage (target in [data_collection.md](data_collection.md)), or ship without the hint. Players already choose the shot, so nothing breaks. |
| **Coaching Studio** (older Streamlit app): Bowl Release pro poses and stats, JUCricket images and classifier, a separate CricShot10k panel | **Non-commercial or unclear** (CC BY-NC-ND, academic only, non-commercial) | Replace them or get permission; don't sell Coaching Studio as it is. |
| **UJ AQA CricketVision** | **No licence.** Not used. | Written permission from the authors before any use beyond internal evaluation. |
| Research papers (Taliep 2008, Peploe 2014/2019, Peploe 2016 thesis, Olivier 2023) | Cited as facts with references. Olivier is CC BY 4.0. Peploe 2014 is CC BY-NC-ND 3.0, and the 2019 paper and the thesis are CC BY-NC-ND 4.0. Taliep is "private study or non-commercial research", with acknowledgement. The PDFs in `data/papers/` are for reading only. | Cite; don't copy text, tables or figures into the product. Numbers used as suggested starting values must be re-set by a coach from our own clips before a paid launch. |
| **RTMPose** (`rtmlib`, installed 2026-11-13 for internal testing only) | **Unclear for commercial use.** The code and weights are Apache 2.0, but the training data includes research-only datasets (body7 mix; the YOLOX detector was trained on Human-Art). | Legal check before any switch from MediaPipe ([pose_model_plan.md](pose_model_plan.md)). Not used by CoachMe. |

## Licence table

| Dataset | Licence (as found) | Commercial use allowed? | What CoachMe uses it for | Risk if CoachMe is sold |
|---|---|---|---|---|
| **CricShot10k** (`data/CricShot10k-main/`, plus derived caches in `data/processed/`, `data/raw/`) | No LICENSE file. README: *"Note that the dataset is intended solely for non-commercial research purposes, and the copyright of the original videos remains with the respective rights holders. Any research use of the dataset should include an appropriate citation."* | **No** | The frozen shot classifier `models/exp18_centre_crop/` (the "did you mean …?" hint and the 0.945 confidence threshold). CricShot10k clips were also used for CoachMe's tests, demo reports and screenshots. | **High.** The classifier weights are trained on non-commercial data, and the clips are broadcast footage owned by the broadcasters. Shipping the weights in a paid app, or showing the clips, isn't covered by the README's terms. |
| **Cricket Bowl Release Challenge** (`data/archive (3)/` = Kaggle data; `data/cricket-bowl-release-challenge-main/` = code repo) | Code repo: Apache 2.0, with the header *"Copyright 2022 SportRadar. All rights reserved."* Data: README: *"The dataset are relased publicly, under [CC BY-NC-ND 4.0 LICENCE], for research purposes only."* and *"The challenge data is hosted on Kaggle and available under the CC BY-NC-ND 4.0 license."* | **No** for the data (NonCommercial and NoDerivatives). Yes for the repo's code only. | **Not used by CoachMe.** | None for CoachMe today. **High for Coaching Studio:** `data/pro_poses/bowling/*.npy` are pose extractions from these videos, which makes them a derivative (ND). It also shows bowl-release stats and refers to `data/bowl_release_weights.pth` in `src/coaching/sequence_aligner.py`. |
| **JUCricket** (`data/JUCricket-main/`) | LICENSE file: *"MIT License, Copyright (c) 2026 Utathya Aich"* (it covers "the Software"). README: *"📜 License — Academic and research use only."* The full dataset is unreleased: *"Dataset will be publicily available once the paper is accepted."* | **Unclear; treat as no.** The MIT file covers the code, and the README restricts the data to academic use. The images are broadcast frames. | **Not used by CoachMe.** | None for CoachMe today. **Medium–high for Coaching Studio**, which displays JUCricket sample images (broadcast frames) and loads `src/models/ju_cricket_classifier.py`. |
| **UJ AQA CricketVision** (`data/uj-aqa-cricketvision-main/`) | **No licence anywhere** (no LICENSE file; nothing in the README, the dataset README, the code README or the notebook). The only condition stated is *"If you find this dataset or code useful, please cite the following paper"*. The clips are *"collected from international cricket footage"*. | **Unclear.** With no licence, the default is that no rights are granted, and the footage belongs to the broadcasters. | **Not used** (proposed for internal validation only). | Low if used only for internal evaluation that never ships. **High** if CoachMe ships anything trained on it or shows its frames. Before relying on it, email the authors (Moodley and van der Haar, University of Johannesburg) for written terms. |

### Flags: currently used by Coaching Studio or CoachMe, and non-commercial or unclear

1. **CoachMe uses the CricShot10k-trained classifier (non-commercial).** This is the only dataset dependency in
   CoachMe. Because the user already picks the shot and the classifier is only a hint, a commercial build could
   drop `coaching/shot_classifier.py` without losing any coaching feature.
2. **Coaching Studio** (`src/dashboard/page_modules/coaching_studio.py`, the older Streamlit app) uses:
   - Bowl Release pro poses and stats (CC BY-NC-ND);
   - JUCricket images and a JUCricket classifier (unclear, academic only);
   - a separate CricShot10k classifier panel (non-commercial).

   All three would need replacing before Coaching Studio is sold.
3. **Demo material.** The published sample reports and CoachMe screenshots contain CricShot10k broadcast
   frames. That's fine for private review, but they shouldn't appear on a product page or in marketing.

Nothing has been removed or changed; this is a report only.

Other components, for completeness (not datasets, not audited in depth):
- MediaPipe pose models (`models/mediapipe/*.task`) are Apache 2.0.
- The EfficientNet-B0 ImageNet weights from torchvision are under BSD-3 code terms. The ImageNet data terms
  themselves are research-oriented, which is a common grey area.

## UJ AQA CricketVision inventory

**What's on disk.** `JSON.zip` was extracted to `data/uj-aqa-cricketvision-main/extracted/JSON/JSON/` (203
files); the zips are kept. `Videos.zip` held 203 `.mp4` files totalling 24 GB that are **all zero bytes**:
placeholders with no video data. The extracted copies were deleted, and a note was left in `extracted/`. The
real videos are only on the authors' Dropbox.

**Structure.**
- There are 203 long match videos, one file per batter-video (`P1_V1` … `P9_V6`), across 9 batters.
- They are not single-stroke clips: the strokes are marked inside each video with VGG Image Annotator (VIA)
  temporal segments.
- Each stroke has 3 phase segments (buildup, execution, follow-through), each with a start and end time in
  seconds.
- Each stroke also has 3 keyframes, one per phase. Each keyframe has a batter bounding box and five scores:
  head, shoulder, hands, hips and feet.
- Extra attributes, one per keyframe:
  - handedness, on the buildup keyframe;
  - front or back foot and stroke type, on the execution keyframe;
  - "dismissed", on the follow-through keyframe.

**Counts.**
- 8,198 strokes have all five execution scores; the README says 8,182.
- Per batter: P1 1,635, P2 1,193, P3 746, P4 618, P5 1,447, P6 1,414, P7 784, P8 151, P9 210.
- Strokes:

  | Stroke | Count |
  |---|---:|
  | Cut | 2,328 |
  | Off drive | 1,660 |
  | Block | 1,536 |
  | Glance | 1,040 |
  | Hook | 822 |
  | On drive | 805 |
  | Missing | 7 |

- No sweeps were labelled, even though the annotation schema has a Sweep option.
- Foot: front 5,255, back 2,929. Batters: right-handed 5,381, left-handed 3,027.

**Clip length.** Median phase lengths are 0.76 s (buildup), 0.14 s (execution) and 0.46 s (follow-through). That
makes a stroke about 1.4 s in total, so per-stroke clips would need padding (see below).

**Resolution.** It's unknown without the videos. Bounding-box coordinates reach x = 1372 and y = 1001, which
suggests HD (1280×720 or 1920×1080) in VIA display coordinates.

**Camera angle.** The guideline's example frames (`docs/eval/uj_aqa_samples/`) are the **main broadcast camera
from behind the bowler's end, on a telephoto lens: front-on to the batter**, not side-on. Broadcast coverage
zooms and cuts between shots.

### The quality scores

- **What is scored.** Five body parts (head, shoulders, hands, hips, feet) are scored at one keyframe in each
  phase.
- **Rubric.** The supplemental PDF is a per-shot rubric drawn as lines over a front-on frame:
  - head in line with the feet;
  - shoulders and hips level with each other, and side-on;
  - hands directly below the eyes;
  - feet in line with the head.

  Angle bands are 0–7° (5 to 10 points), 7–15° (0 to 5 points) and over 15° (0 points). Every shot uses the same
  rubric.
- **Scale.**
  - The VIA option labels read "1" to "10", but the stored values are option IDs 0–9.
  - The README's "competency 0–10" is the mean of the five raw 0–9 execution values. Binning that mean
    reproduces the README's table almost exactly:

    | Band | README | Recomputed |
    |---|---:|---:|
    | 0–3 | 1,497 | 1,498 |
    | 4–6 | 2,391 | 2,392 |
    | 7–8 | 2,516 | 2,520 |
    | 9–10 | 1,778 | 1,788 |

  - So the true scale is 0–9.
- **Distribution.**

  | Phase | Mean (body parts) | Spread (SD) |
  |---|---|---|
  | Execution | 5.2–5.9 | about 2.5 |
  | Buildup | higher | narrower |
  | Follow-through | lowest | — |

  Batter means range from 1.8 (P8) to 6.4 (P7). The batter explains 12% of score variance and the video 25%.
- **The body-part scores are almost one score.** Head, shoulder, hands, hips and feet correlate r = 0.93–0.98
  with each other. In practice the annotator gave each stroke an overall impression; the body-part detail isn't
  independent information.
- **Who scored it, and how many raters.**
  - No local file names the annotators or says whether they were coaches.
  - There is one score per stroke and no inter-rater data.
  - The README calls it "Action Quality Assessment", and the paper reports Spearman 0.84 for its model against
    these labels.
  - Rater details may be in the main WACV paper, which isn't in the repo. **Treat it as a single, unverified
    rater until the paper says otherwise.**

### Mapping UJ AQA strokes to CoachMe shots

| UJ AQA stroke (count) | CoachMe shot | Match quality |
|---|---|---|
| Block (1,536) | `forward_defensive` (front-foot blocks only; back-foot blocks → back-foot defence, not coached yet) | good |
| Cut (2,328) | `square_cut` / `late_cut` | **not separable**: one UJ label covers both |
| Glance (1,040) | `flick` | approximate (a glance is finer, often off the back foot) |
| Hook (822) | `hook` | good |
| Off drive (1,660), On drive (805) | `front_foot_drive` (front-foot ones; back-foot drives → no CoachMe shot) | good |
| — | `pull`, `lofted`, `down_the_wicket` | **no UJ AQA equivalent** |

**Camera.** UJ AQA is front-on broadcast footage (from behind the bowler). That view shows exactly what a
side-on camera can't: sideways head movement, head inside/over the line of the ball, and level shoulders and
hips, which is what its scoring rubric measures. So it is most useful for a possible future **front-on camera
mode** (e.g. the `head_inside_line` checks for pull and hook), not for validating today's side-on metrics.

**Status:** no licence; awaiting the authors' permission (you're contacting them). Nothing from it is used, and
the videos haven't been downloaded.
