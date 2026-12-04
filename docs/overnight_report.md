# Overnight report: frame-feature experiments (5–6 Nov 2026)

**Result: the final BASE is `frames_crop`. Over 3 seeds it scores 71.0 % ± 0.5 val accuracy and 0.671 ± 0.006
val macro F1.** For comparison, `frames_effnet` scored 66.3 % and the best pose model scored 44.4 %. Cropping to
the batter is the only change tonight that cleared the 3-point rule. Dropout and flip both tied. Everything here
is on the grouped val split. The test set was not read.

## 1. Every run tonight

All runs use seed 42 unless named otherwise, the grouped split, and the BiLSTM with 2 layers, dropout 0.5, wd 1e-3,
lr 1e-4 and patience 8. Train–val gap is train accuracy minus val accuracy at the best epoch.

| # | Run | Change from its parent | Val acc | Macro F1 | Best epoch | Train acc at best | Gap |
|---|-----|------------------------|:-------:|:--------:|:----------:|:-----------------:|:---:|
| 10 | `frames_effnet` (reference, from yesterday) | — | 66.3 % | 0.621 | 13 | 99.9 % | 33.5 pts |
| 11 | `frames_meanpool_lr` | logistic regression on the mean frame, C=0.1 | 58.4 % | 0.545 | — | 93.9 % | 35.6 pts |
| 12 | `frames_h64` | hidden 256 → 64 | 59.5 % | 0.554 | 20 | 99.1 % | 39.6 pts |
| 13 | `frames_dropout` (**weaker base, not a fair dropout test**) | `frames_h64` + input dropout 0.3 + 10 % frame dropout | 58.9 % | 0.561 | 27 | 88.8 % | 29.8 pts |
| 14 | `frames_dropout_h256` | `frames_effnet` + input dropout 0.3 + 10 % frame dropout | 66.9 % | 0.632 | 25 | 99.9 % | 33.0 pts |
| 15 | `frames_flip` | #14 + flip (mirrored cache, p=0.5, same label) | 67.0 % | 0.639 | 26 | 99.6 % | 32.6 pts |
| 16 | **`frames_crop`** | #15 on batter-crop features | **71.6 %** | **0.676** | 23 | 99.7 % | 28.1 pts |
| 16 | `frames_crop_seed1` | seed 1 | 70.6 % | 0.674 | 34 | 99.9 % | 29.3 pts |
| 16 | `frames_crop_seed2` | seed 2 | 70.9 % | 0.664 | 10 | 97.4 % | 26.5 pts |

`frames_meanpool_lr` tried C at 0.01 (57.6 %, F1 0.552), 0.1 (58.4 %, 0.545) and 1 (56.5 %, 0.507), so its C was
chosen on val accuracy. Checkpoints are in `models/exp11_…` to `models/exp16_frames_crop_seed2/`. Per-class tables
and confusion matrices are in `docs/eval/exp<N>_*_val.txt` and `.png`, and curves are in `docs/curves/`.

## 2. Decisions

The rules: a run is better only if it is at least 3.0 points higher in val accuracy. Ties are broken by macro F1 at
least 0.02 higher, then the smaller gap, then the simpler config.

| Step | Comparison | Val acc | Macro F1 | Gap | Rule that decided it | BASE after |
|------|------------|---------|----------|-----|----------------------|------------|
| 1 | `frames_dropout_h256` vs `frames_effnet` | 66.9 vs 66.3, tie (+0.6) | 0.632 vs 0.621, +0.011, not enough | 33.0 vs 33.5 | tie-break 2, smaller gap | `frames_dropout_h256` |
| 2 | `frames_flip` vs BASE | 67.0 vs 66.9, tie (+0.1) | 0.639 vs 0.632, +0.007, not enough | 32.6 vs 33.0 | step 2 rule: a win or a tie moves BASE | `frames_flip` |
| 3 | `frames_crop` vs BASE | 71.6 vs 67.0, **+4.6** | 0.676 vs 0.639 | 28.1 vs 32.6 | at least 3.0 points higher | **`frames_crop`** |

Step 1 was decided by a 0.5-point gap difference. The seed spread below (±0.5 accuracy) shows that dropout and
flip didn't measurably help or hurt. They stay in the final config only because the rules kept them.

## 3. Final BASE

- **Features:** EfficientNet-B0 (ImageNet, frozen) vectors from frames cropped to a per-clip batter box, 1280-dim,
  first 90 frames. Normalisation stats come from the grouped train split (`cropgrp`).
- **Model:** BiLSTM with hidden 256, 2 layers, dropout 0.5, mean-pooled.
- **Training:** AdamW with lr 1e-4 and wd 1e-3, cosine schedule, class-weighted CE with label smoothing 0.1, batch 16,
  patience 8.
- **Augmentation:** input dropout 0.3, 10 % frame dropout (frames are removed), and flip using the mirrored crop
  cache with p=0.5.
- **Command** (`--seed` is 42, 1 or 2):

```bash
py -3 scripts/train.py --features frames \
    --frame-dir data/processed/frame_features_effb0_crop --flip-dir data/processed/frame_features_effb0_crop_flip \
    --train data/processed/cricshot10k_v2_vidgrp_train.csv --val data/processed/cricshot10k_v2_vidgrp_val.csv \
    --stats-prefix cropgrp --out-dir models/exp16_frames_crop --run-name frames_crop \
    --workers 0 --epochs 50 --patience 8 --seed 42 --hidden 256 --dropout 0.5 --weight-decay 1e-3 \
    --input-dropout 0.3 --frame-dropout 0.1 --flip
```

| Over seeds 42, 1 and 2 | Mean ± sample std |
|------------------------|-------------------|
| Val accuracy | **71.0 % ± 0.5** (71.6, 70.6, 70.9) |
| Val macro F1 | **0.671 ± 0.006** (0.676, 0.674, 0.664) |

## 4. Final BASE per-class F1 and confusions

| Class | Val clips | F1 mean ± std (3 seeds) |
|-------|:---------:|:-----------------------:|
| lofted | 306 | 0.775 ± 0.010 |
| flick | 133 | 0.753 ± 0.006 |
| defensive | 86 | 0.734 ± 0.021 |
| hook | 76 | 0.717 ± 0.016 |
| square_cut | 48 | 0.663 ± 0.037 |
| down_the_wicket | 128 | 0.659 ± 0.014 |
| late_cut | 44 | 0.554 ± 0.063 |
| pull | 73 | 0.517 ± 0.032 |

Top 5 confused pairs, averaged per seed (seed 42 alone in brackets):

| True → predicted | Clips per seed |
|------------------|:--------------:|
| lofted → down_the_wicket | 40.3 (42) |
| down_the_wicket → lofted | 33.0 (31) |
| flick → defensive | 19.0 (19) |
| pull → hook | 15.3 (15) |
| pull → lofted | 11.7 (8) |

`lofted` vs `down_the_wicket` is still the largest error by a wide margin, with about 73 clips per seed across
both directions. Cropping didn't reduce it: `frames_flip` had 76 and `frames_crop` (seed 42) has 73. This is the
pair your label audit covers.

## 5. Caveats

- **The crop gain has two possible causes.** The old pipeline squashed each 896×540 frame to 224×224. The crop is
  square, so it also removes that distortion. In 61 % of clips the box is the full frame height (540 px), which
  means the crop mainly trims the sides, removing stadium and showing more of the batter. Tonight's runs can't
  separate how much of the +4.6 comes from less background vs no distortion.
- **Boxes come from MediaPipe's single detected person, and nothing checks that it's the batter.** 24 sampled boxes
  all contained the batter, but that isn't proof for all 6,765 clips. Every clip got a box (6,765 / 6,765), so
  0 clips fell back to the full frame. Only 3 clips had a pose in under 25 % of frames.
- **Val has been used to choose many times.** Seven configs were compared on the same 894 clips, so the 71 % is
  slightly optimistic. The test read is what corrects for this.
- **Overfitting is still large.** Train still reaches 97–100 %, and the gap is about 26–29 points.
- **The models depend on cached features.** Each run needs its matching cache folder. `frames_crop` needs both
  `data/processed/frame_features_effb0_crop/` and `…_crop_flip/`.

## 6. What failed or was skipped

Nothing was skipped. Steps 1–4 all ran, and none needed the crash rule.

- **The first flip extraction stopped with exit code 4 after 556 clips** (before tonight's rules started), with no
  error logged. It resumed cleanly, and every check passed: 6,765 / 6,765 clips, frame counts match, none identical
  to the originals, and re-extracted samples match exactly.
- **A session restart killed `frames_h64` at epoch 3.** It was rerun from epoch 1 rather than resumed, because
  `--resume` doesn't restore the RNG or LR scheduler.
- **The tool safety check was down for a while.** It blocked a few evaluation commands until it came back. Nothing
  was lost.
- **Step 3 timing:** raw landmarks weren't saved, so MediaPipe Pose was run again. The estimate was about 0.7 h,
  under the 3 h limit, and it actually took 15 min. The two crop caches took 26 and 24 min. Free disk stayed at
  479 GB or more.

## 7. Recommended next steps

1. **Your label audit** of `docs/eval/lofted_vs_dtw.csv`: 80 `frames_effnet` val clips, 38 lofted→dtw and 42
   dtw→lofted. If it leads to a label rule, apply it to all splits and rerun `frames_crop`.
2. **Separate the crop effect from the aspect-ratio fix** with one run: a centred 540×540 crop with no pose box,
   same config. If it scores close to 71 %, the gain is mainly from removing the distortion.
3. **Your final test read** of `frames_crop` (seed 42), once the audit is settled. It's one command, with `--test`
   pointing at the grouped test CSV and `--frame-dir` at the crop cache.
4. **Then attack overfitting or capacity:** fine-tune the last EfficientNet blocks on crops, or use a temporal
   backbone. Both cost much more on CPU than tonight's cached-feature runs.

## Code changes tonight

- `scripts/train.py`: adds `--input-dropout`, `--frame-dropout`, `--frame-dir` and `--flip-dir`. `--flip` in frames
  mode now uses the mirrored cache. Defaults are unchanged, so earlier runs reproduce exactly.
- `scripts/evaluate.py`: adds `--frame-dir`.
- `scripts/extract_frame_features.py`: adds `--flip` and `--crop`. Each writes its own cache and log.
- New scripts:
  - `scripts/extract_crop_boxes.py` writes `data/processed/cricshot10k_crop_boxes.csv`.
  - `scripts/frames_meanpool_lr.py` runs the logistic regression baseline.
- New caches in `data/processed/`:
  - `frame_features_effb0_flip/`
  - `frame_features_effb0_crop/`
  - `frame_features_effb0_crop_flip/`

No existing checkpoint, cache or CSV was deleted or overwritten. The one exception came before tonight: the old
65-clip test-set audit file was kept as `docs/eval/lofted_vs_dtw_exp1_test.csv` before `lofted_vs_dtw.csv` was
replaced by the val export you asked for.
