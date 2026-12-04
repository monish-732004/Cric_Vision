# Phase 2 — Experiments

## Fixed configuration (identical across every experiment)

| Setting | Value | Notes |
|---------|-------|-------|
| Features | **v2** — 111 raw/frame → 222-dim with velocity | pose (27) + hand landmarks (84) |
| Backbone | BiLSTM | |
| hidden | **256** per direction | surviving v2 checkpoint `bilstm_8class_v2_best.pt` used 128 |
| layers | **2**, bidirectional | |
| dropout | **0.5** | |
| weight_decay | **1e-3** | |
| learning rate | 1e-4, cosine anneal to 1e-6 | |
| label smoothing | 0.1 | |
| loss | class-weighted cross-entropy (inverse freq) | except exp 7 |
| batch size | 16 | |
| patience | 8 (early stopping on val_acc) | |
| seq_len | 90 frames | median clip has only 24 real frames; the rest is masked padding |
| seed | 42 | random / numpy / torch |

These are the defaults baked into `scripts/train.py` and are also passed explicitly in every command
below. Only the one variable named in each experiment changes.

## v2 feature layout (per frame, 111 dims before velocity)

| Index | Count | Content |
|-------|-------|---------|
| 0–7   | 8  | joint angles (deg) |
| 8–15  | 8  | angular velocity (pre-computed) |
| 16–23 | 8  | angular acceleration (pre-computed) |
| 24–26 | 3  | centre-of-mass x / y / z |
| 27–68 | 42 | right hand — 14 landmarks × 3 (wrist-relative, scale-invariant) |
| 69–110| 42 | left hand  — 14 landmarks × 3 |

`train.py` then appends `np.diff` of all 111 channels → 222-dim input.

## Bug fixes applied before any experiment

| Issue | Fix | File |
|-------|-----|------|
| B1 — early-stopping state lost on resume | `save_checkpoint` persists `stopper_best`/`stopper_counter`; `--resume` restores them | `scripts/train.py` |
| Leakage — clips from one video span splits | `--group-by-video` uses **StratifiedGroupKFold** (balanced classes, zero group overlap) | `scripts/split_dataset.py` |
| Reproducibility | `--seed` seeds random / numpy / torch before any data or model construction | `scripts/train.py` |

**On B2 (flip):** the earlier claim that flip "corrupts labels" was wrong. Shot names are
batter-relative — a mirrored `square_cut` is a left-hander's `square_cut`, the same class. So no label
remap is needed and `FLIP_LABEL` stays empty. Flip is simply **off in the baseline** to keep it simple,
and returns as its own experiment (`flip_on`). The mirror is implemented as `flip_features()` in
`scripts/train.py` and applied **before** the velocity concat, so the velocity channels are derived from
the flipped frames. For v2 it:
- swaps the L/R angle pairs (R/L elbow, knee, hip) in the angle / angular-velocity / angular-accel blocks,
  and leaves indices 6 and 7 and their derivatives unchanged;
- negates CoM x (col 24), leaves y/z;
- swaps the right-hand (27:69) and left-hand (69:111) landmark blocks **and negates every landmark's
  x-coordinate** (28 x-columns across the two hands).

**`flip_on` is blocked: `flip_features` is not yet a true mirror.** `scripts/test_flip.py` currently
fails on purpose. It mirrors synthetic raw landmarks (`x → 1−x`), re-extracts features and compares every
column except dead KI-1 (7/15/23). It has not been run on real clips, because raw landmarks aren't saved.
- **KI-2:** columns 6/14/22 fail. The true mirror of `shoulder_angle` is the left-shoulder angle, which
  isn't stored, so no in-vector transform can be correct.
- **Flip runs after normalisation.** It negates com_x about the train mean (0.421), not the frame centre
  (0.5), which is about 0.79 std off. Paired angles are off by up to about 0.09 std.
- **Columns 7/15/23 aren't harmless under flip.** They equal 5/13/21 on real data, but flip swaps only
  5/13/21, so the columns differ only on flipped clips. The true mirror of column 7 is column 4.

## Results

The old 43.3 % run is `models/bilstm_8class_v2_best.pt`: v2 features (222-dim), hidden=128, leaky split. It
differs from exp 0 in more than one setting, so the 43.3 % → 45.0 % change can't be attributed to one cause.

Leakage effect, comparing the same epochs: val accuracy averages 41.8 % (exp 0) vs 40.5 % (exp 1) over epochs
13–25, and epoch-to-epoch noise is about 1.3 points. Accuracy from predicting only `lofted` is 34.2 % on the
grouped test set.

| # | Experiment | Single change | Split | Best val acc | Best val loss | Best epoch | Train–val gap | Test acc | Weakest F1 |
|---|------------|---------------|-------|:------------:|:-------------:|:----------:|:-------------:|:--------:|------------|
| 0 | `baseline_clean` | reference | v2 leaky | 45.0 % | 1.911 | 36 | 22.0 pts | 42.2 % (leaky) | late_cut 0.313 (val) |
| 1 | `split_by_video` | leak-free split | v2 grouped | 41.7 % | 2.082 | 17 | 15.1 pts | 40.6 % | pull 0.183 (val) |
| — | **← STOP & report exp0 vs exp1 here** | | | | | | | | |
| 2 | `flip_on` | flip aug on (no remap) | v2 grouped | _staged_ | | | | | |
| 3 | `no_hands` | zero 84 hand features | v2 grouped | 44.4 % | 2.028 | 27 | 11.9 pts | not read | pull 0.176 (val) |
| 4 | `no_com` | zero CoM 24–26 | v2 grouped | _staged_ | | | | | |
| 5 | `norm_com` | body-normalised CoM | v2 grouped | _staged_ | | | | | |
| 6 | `no_double_vel` | diff only position-like channels (not 8–23) | v2 grouped | _staged_ | | | | | |
| 7 | `balanced_sampler` | balanced sampler, unweighted loss | v2 grouped | _staged_ | | | | | |
| 8 | `window_45` | 45-frame sequences | v2 grouped | _staged_ | | | | | |
| 9a | `handcrafted_baseline` | logistic regression on summary features | v2 grouped | 30.7 % | — | — | 18.7 pts | 31.9 % | pull 0.129 (val) |
| 9b | `handcrafted_baseline` | gradient-boosted trees on summary features | v2 grouped | 39.3 % | — | — | 60.7 pts | 38.8 % | square_cut 0.039 (val) |
| 10 | `frames_effnet` | cached EfficientNet-B0 frame vectors (1280-dim), no velocity, flip or noise, instead of pose | v2 grouped | 66.3 % | 1.748 | 13 | 33.5 pts | not read | late_cut 0.483 (val) |

| 11 | `frames_meanpool_lr` | logistic regression on the mean of real frames, C=0.1 chosen on val from 0.01/0.1/1 | v2 grouped | 58.4 % | — | — | 35.6 pts | not read | late_cut 0.339 (val) |
| 12 | `frames_h64` | hidden=64 instead of 256 | v2 grouped | 59.5 % | 1.908 | 20 | 39.6 pts | not read | pull 0.357 (val) |
| 13 | `frames_dropout` (**weaker base, not a fair dropout test**) | `frames_h64` + input dropout 0.3 + 10 % frame dropout | v2 grouped | 58.9 % | 1.882 | 27 | 29.8 pts | not read | pull 0.356 (val) |
| 14 | `frames_dropout_h256` | `frames_effnet` + input dropout 0.3 + 10 % frame dropout | v2 grouped | 66.9 % | 1.818 | 25 | 33.0 pts | not read | pull 0.471 (val) |
| 15 | `frames_flip` | `frames_dropout_h256` + flip (cached mirrored clip, p=0.5, same label) | v2 grouped | 67.0 % | 1.831 | 26 | 32.6 pts | not read | pull 0.507 (val) |
| 16 | `frames_crop` | `frames_flip` on batter-crop features (pose box per clip, crop and crop-flip caches) | v2 grouped | 71.6 % | 1.726 | 23 | 28.1 pts | not read | pull 0.554 (val) |
| 16s1 | `frames_crop_seed1` | seed 1 | v2 grouped | 70.6 % | 1.693 | 34 | 29.3 pts | not read | pull 0.496 (val) |
| 16s2 | `frames_crop_seed2` | seed 2 | v2 grouped | 70.9 % | 1.647 | 10 | 26.5 pts | not read | late_cut 0.482 (val) |

| 17 | `crop_plain` | `frames_crop` without dropout or flip (`frames_effnet` settings on pose-box crops) | v2 grouped | 70.6 % | 1.674 | 15 | 29.4 pts | not read | pull 0.457 (val) |
| 17s1 | `crop_plain_seed1` | seed 1 | v2 grouped | 69.5 % | 1.663 | 15 | 30.5 pts | not read | (see eval file) |
| 17s2 | `crop_plain_seed2` | seed 2 | v2 grouped | 70.0 % | 1.625 | 14 | 29.9 pts | not read | (see eval file) |
| 18 | `centre_crop` | `frames_crop` with a plain centred square crop (side = frame height, 540 px) instead of the pose box | v2 grouped | 71.3 % | 1.684 | 15 | 27.9 pts | see final results | late_cut 0.565 (val) |
| 18s1 | `centre_crop_seed1` | seed 1 | v2 grouped | 70.7 % | 1.706 | 20 | 28.8 pts | see final results | late_cut 0.474 (val) |
| 18s2 | `centre_crop_seed2` | seed 2 | v2 grouped | 72.3 % | 1.627 | 23 | 27.7 pts | see final results | pull 0.547 (val) |

Three-seed val summary (seeds 42, 1, 2; mean ± sample std):

| Config | Val acc | Val macro F1 | Mean gap |
|--------|---------|--------------|----------|
| `frames_crop` (pose box, dropout and flip) | 71.0 % ± 0.5 | 0.671 ± 0.006 | 28.0 pts |
| `crop_plain` (pose box, no dropout or flip) | 70.0 % ± 0.6 | 0.658 ± 0.008 | 29.9 pts |
| `centre_crop` (centred square, dropout and flip) | 71.4 % ± 0.8 | 0.670 ± 0.011 | 28.1 pts |

### FINAL config, locked before the test read

**FINAL = `centre_crop`.** This was written down before any test evaluation of the frame models.

The rule, set by the user for these control runs: on a tie, the simpler config wins, and this overrides the older
gap tie-break. Not needing pose at inference counts as the most important simplification.

- `centre_crop` vs `frames_crop` on 3-seed means: 71.4 vs 71.0, a tie (+0.4, under 3 points). Simpler wins, so
  `centre_crop`, which needs no pose detection.
- For the record, `crop_plain` vs `frames_crop`: 70.0 vs 71.0, also a tie. Under the same rule `crop_plain` would
  win that pairing, but `crop_plain` still needs the pose box. The user's rule picks `centre_crop` whenever it
  ties `frames_crop`, and it does.
- **What this means:** the pose-box crop gave no measurable gain over a plain centred square. The +4.6 points of
  `frames_crop` over `frames_flip` came from removing the 896×540 → 224×224 squash and trimming the sides, not from
  locating the batter.

Only `centre_crop` (seeds 42, 1, 2) is evaluated on the grouped test set. No other config is.

**Test read (done once, now frozen):** 68.0 % ± 1.5 accuracy and 0.625 ± 0.004 macro F1 (seeds: 66.7 / 69.6 /
67.8 %). That is 3.4 points below val. Details are in `docs/final_results.md`. No further tuning against the test
set.

**Earlier three-seed result, `frames_crop` over seeds 42, 1 and 2:** val accuracy 71.0 % ± 0.5 and macro F1 0.671 ± 0.006 (sample
std). The full write-up is in `docs/overnight_report.md`.

### Overnight decisions

Rule order: at least 3.0 points of val accuracy wins. Within 3 points, the tie breaks on macro F1 (at least 0.02
higher), then the smaller train–val gap, then the simpler config.

| Comparison | Val acc | Macro F1 | Gap | Deciding rule | Result |
|------------|---------|----------|-----|---------------|--------|
| `frames_dropout_h256` vs `frames_effnet` | 66.9 vs 66.3 (tie, 0.6) | 0.632 vs 0.621 (0.011, under 0.02) | 33.0 vs 33.5 pts | smaller gap | BASE = `frames_dropout_h256` |
| `frames_flip` vs BASE | 67.0 vs 66.9 (tie, 0.1) | 0.639 vs 0.632 (0.007, under 0.02) | 32.6 vs 33.0 pts | step rule: a win or tie moves BASE | BASE = `frames_flip` |
| `frames_crop` vs BASE | 71.6 vs 67.0 (+4.6) | 0.676 vs 0.639 | 28.1 vs 32.6 pts | at least 3.0 points higher | BASE = `frames_crop` (final) |

Runs 10 onward use the frame-feature configuration: 1280-dim EfficientNet-B0 vectors, no velocity. Macro F1 and
per-class results are in `docs/eval/exp<N>_*_val.txt`. Run 11 has no epochs, so it has no best epoch or val loss;
`class_weight="balanced"` stands in for the weighted loss. Run 13 changes two things at once because it was
specified as one dropout bundle. Frame dropout removes frames rather than zeroing them.

Experiments 2 and 4–8 are paused: the next work moves to frame features. Pose stays in use for coaching.

Differences under 3 points of accuracy count as noise.

**Do the hand features help without leakage? No evidence that they do.** `no_hands` is 2.7 points above exp 1 on
val (one seed), which counts as a tie. Hands appear in only 1.5 % of frames and 79.3 % of clips have none, so
this tests the features as extracted, not whether hand information is useful. With hands, train accuracy rises
faster (63.4 % vs 55.1 % at epoch 25) with no val gain.

## Label audit: lofted vs down_the_wicket

A blind audit using `scripts/audit_clips.py`: labels and predictions were hidden, and clips were shuffled with
seed 0. The question for each clip was whether the batter visibly steps out, and whether the ball is hit in the
air.

**Audit 1: the 80 val clips where `frames_effnet` confused the two** (`docs/eval/audit_results.csv`).

| Your answer | down_the_wicket (42) | lofted_legside (16) | lofted_offside (22) |
|-------------|:--------------------:|:-------------------:|:-------------------:|
| Both (stepped out, in the air) | 7 | 0 | 0 |
| Lofted only (in crease, in the air) | 24 | 8 | 18 |
| DTW only (stepped out, on the ground) | 1 | 0 | 0 |
| Can't tell | 10 | 8 | 4 |

**Audit 2: control set of 40 random val clips** (`docs/eval/audit_control_results.csv`). These were drawn with
seed 1, regardless of prediction, and excluded the 80 above.

| Your answer | down_the_wicket (20) | lofted_legside (10) | lofted_offside (10) |
|-------------|:--------------------:|:-------------------:|:-------------------:|
| Lofted only | 11 | 6 | 7 |
| Can't tell | 9 | 4 | 3 |
| Both / DTW only | 0 | 0 | 0 |

`frames_effnet` predicted 18 of the 20 control `down_the_wicket` clips correctly (the other two went to flick and
late_cut), and 17 of the 20 lofted clips.

**Conclusion: keep all 8 classes and change no labels.** In this dataset, `down_the_wicket` is very likely a
lofted hit straight down the ground, which is a direction label rather than footwork. Only 8 of 62 audited
`down_the_wicket` clips showed a visible step-out, and none in the random control. The model still separates most
control clips correctly, so the visual cue it uses is probably the shot direction or the follow-through. The
lofted↔DTW confusion is therefore a direction ambiguity, like the legside/offside split that was already merged,
not label noise.

**The class definition is unconfirmed.** The CricShot10k README in `data/CricShot10k-main/` lists only class names
and counts ("Down The Wicket: 844", "Lofted Legside: 1094", "Lofted Offside: 1054") and doesn't define them. The
paper (IEEE Access, doi 10.1109/ACCESS.2026.3663220) isn't in the data folder, and the bundled notebooks don't
mention the class. The README does say clips are "one-second shot videos", trimmed automatically from a start
frame found by YOLO striker, bowler and ball detectors. That fits what we saw: clips start at the bowler-end wide
shot, so footwork before the clip starts is never shown.

Caveats:
- One auditor judged these clips, on 0.8 s clips at small scale.
- "Can't tell" was common: 19 of 62 `down_the_wicket` clips and 19 of 58 lofted clips.
- Excluding the 80 means the control covers only the `down_the_wicket` clips the model didn't call lofted.

## Future ideas (not built yet)

- **Zoom-aware batter crop.** Most clips start on a wide shot from the bowler's end, with the batter tiny at the
  far crease, and the broadcast camera then **zooms and pans** in on the batter during the clip.

  *Correction:* this was first described as a camera cut. Frame-difference and histogram checks found no hard
  cuts; it is a continuous zoom. The coaching background tracker measures 1.7–2.1× zoom and 90–340 px of pan
  on the clips checked.

  The current pose box is one union over the whole clip, so it covers the bowler early on and the batter later.
  That is why 61 % of boxes are full frame height. Early in the clip, MediaPipe often tracks the bowler, not the
  batter. Two options:
  - a per-frame box around the batter, which needs a way to pick the batter rather than the largest person;
  - estimating the zoom per frame (as `coaching/pose.py` already does for its camera check) and cropping
    the batter at a constant scale.

  Either should give the model a larger, steadier view of the bat and feet. Any step-out happens around release,
  early in the clip while the camera is still wide, so that part needs the most zoom.

## Splits

- **v2 leaky** (exp 0): `cricshot10k_v2_{train,val,test}.csv` — stratified clip-level split. Clips from one
  source video can land in different splits (the original leakage), kept only as the reference point.
- **v2 grouped** (exp 1+): `cricshot10k_v2_vidgrp_{train,val,test}.csv` — StratifiedGroupKFold over
  531 source videos. Zero video overlap across splits (asserted). All 8 training classes have ≥22 clips in
  val and test; the two flagged low-count classes (reverse_sweep, scoop) are dropped by `LABEL_REMAP` anyway.

Normalisation stats are recomputed from each run's own train split: `--stats-prefix v2` for exp 0,
`v2grp` for the grouped experiments. Stats are written into the run's `models/<exp>/` directory.

## Commands

```bash
# Exp 0 — clean baseline, v2 LEAKY split
py -3 scripts/train.py \
    --train data/processed/cricshot10k_v2_train.csv \
    --val   data/processed/cricshot10k_v2_val.csv \
    --stats-prefix v2 --out-dir models/exp0_baseline_clean --run-name baseline_clean \
    --workers 0 --epochs 50 --patience 8 --seed 42 \
    --hidden 256 --dropout 0.5 --weight-decay 1e-3

# Exp 1 — same settings, v2 GROUPED (leak-free) split
py -3 scripts/train.py \
    --train data/processed/cricshot10k_v2_vidgrp_train.csv \
    --val   data/processed/cricshot10k_v2_vidgrp_val.csv \
    --stats-prefix v2grp --out-dir models/exp1_split_by_video --run-name split_by_video \
    --workers 0 --epochs 50 --patience 8 --seed 42 \
    --hidden 256 --dropout 0.5 --weight-decay 1e-3

# Test-set eval (exp 1, grouped test set) — per-class F1 + confusion matrix
py -3 scripts/evaluate.py \
    --checkpoint models/exp1_split_by_video/split_by_video_best.pt \
    --test data/processed/cricshot10k_v2_vidgrp_test.csv \
    --stats-prefix v2grp --stats-dir models/exp1_split_by_video

# Summarise a finished run + save its curve
py -3 scripts/summarize_run.py models/exp0_baseline_clean/training_log.csv \
    --plot docs/curves/exp0_baseline_clean.png --name baseline_clean
```

## Known issues — defer to a v3 reprocessing pass (do NOT fix mid-Phase-2)

Fixing these now would re-extract features and invalidate every run in flight, so all Phase 2
experiments stay on the current feature set and these are scheduled for a v3 pass afterwards.

**KI-1 — angle index 7 (`trunk_lean_angle`) is an exact duplicate of index 5 (`left_hip_angle`).**
Both are defined with the same landmark triple `(left_shoulder, left_hip, left_knee)`:
- `src/preprocessing/feature_engineer.py:21` (`left_hip_angle`) and `:23` (`trunk_lean_angle`)
- `scripts/preprocess_cricshot10k_v2.py:66` (index 7 repeats index 5's triple)

Consequence: trunk lean — whatever it was meant to measure (trunk inclination, e.g. the
shoulder-midpoint→hip-midpoint line vs. vertical) — **never entered the data**. Because the velocity
and acceleration blocks are built from the angle block, indices 7, 15 and 23 are all duplicates of
5, 13 and 21. That is **3 of the 27 pose features carrying no new information**.

v3 fix: give `trunk_lean_angle` a real definition.

**KI-2 — `shoulder_angle` (index 6) has no stored mirror.** It measures the right arm only:
`(left_shoulder, right_shoulder, right_elbow)`. v3 fix: add the left-shoulder angle so the pair can swap.

## Notes

- **CPU only** (torch 2.10.0+cpu). ~1.2 min/epoch; early stopping usually ends runs by ~epoch 30–40.
- The regenerated grouped split (StratifiedGroupKFold) balances class proportions far better than the
  first GroupShuffleSplit attempt, which could have starved a rare class in val/test.
- Evaluation output for exp 0 and 1 is in `docs/eval/` (per-class tables and confusion matrices, val and test).
- Keep tuning decisions on val. The grouped test set has now been read once, for exp 1.
