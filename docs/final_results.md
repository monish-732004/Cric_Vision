# CricVision shot classifier: final results

**On the held-out grouped test set (894 clips), the final model scores 68.0 % ± 1.5 accuracy and 0.625 ± 0.004
macro F1 over seeds 42, 1 and 2.** Always predicting `lofted` would score 34.2 %. The best pose model, `no_hands`,
reached 44.4 % on val, and the earlier pose model `split_by_video` read 40.6 % on the test set. Test is 3.4
points below val accuracy (71.4 %).

The final config was chosen on val and written into `docs/experiments.md` before this test read. Only that config
was evaluated on test. **The test numbers are now frozen: nothing may be tuned against them.**

## Final config: `centre_crop`

| Part | Setting |
|------|---------|
| Input | each video frame, centre-cropped to a square (side = frame height, 540 px for 896×540 clips), resized to 224×224, ImageNet-normalised; first 90 frames |
| Frame encoder | EfficientNet-B0, ImageNet weights, frozen, classifier removed → 1280-dim vector per frame |
| Normalisation | per-feature mean/std from the grouped train split (`centregrp`) |
| Sequence model | BiLSTM, hidden 256, 2 layers, dropout 0.5, masked mean-pooling, linear head |
| Classes | 8: defensive, down_the_wicket, flick, hook, late_cut, lofted (legside + offside), pull, square_cut |
| Loss and optimiser | inverse-frequency class-weighted CE with label smoothing 0.1; AdamW, lr 1e-4, wd 1e-3, cosine to 1e-6; batch 16 |
| Stopping | early stopping on val accuracy, patience 8, max 50 epochs |
| Augmentation | input dropout 0.3 on the 1280-dim vectors; 10 % random frame removal; horizontal flip p=0.5 using the cached mirrored features (label unchanged, since shot names are batter-relative) |
| Split | `cricshot10k_v2_vidgrp_{train,val,test}.csv`: StratifiedGroupKFold by source video, zero video overlap |

No pose detection is needed at inference.

Checkpoints:
- `models/exp18_centre_crop/centre_crop_best.pt` (seed 42)
- `models/exp18_centre_crop_seed1/centre_crop_seed1_best.pt`
- `models/exp18_centre_crop_seed2/centre_crop_seed2_best.pt`

Caches:
- `data/processed/frame_features_effb0_centre/`
- `data/processed/frame_features_effb0_centre_flip/`

```bash
# Extract features once
py -3 scripts/extract_frame_features.py --centre-crop
py -3 scripts/extract_frame_features.py --centre-crop --flip
# Train (seed 42; also 1 and 2)
py -3 scripts/train.py --features frames \
    --frame-dir data/processed/frame_features_effb0_centre --flip-dir data/processed/frame_features_effb0_centre_flip \
    --train data/processed/cricshot10k_v2_vidgrp_train.csv --val data/processed/cricshot10k_v2_vidgrp_val.csv \
    --stats-prefix centregrp --out-dir models/exp18_centre_crop --run-name centre_crop \
    --workers 0 --epochs 50 --patience 8 --seed 42 --hidden 256 --dropout 0.5 --weight-decay 1e-3 \
    --input-dropout 0.3 --frame-dropout 0.1 --flip
```

## Val vs test

| Seeds 42, 1, 2 (mean ± sample std) | Val (894 clips) | Test (894 clips) | Test − val |
|------------------------------------|:---------------:|:----------------:|:----------:|
| Accuracy | 71.4 % ± 0.8 (71.3, 70.7, 72.3) | **68.0 % ± 1.5** (66.7, 69.6, 67.8) | −3.4 pts |
| Macro F1 | 0.670 ± 0.011 | **0.625 ± 0.004** (0.621, 0.625, 0.629) | −0.045 |

The drop is expected: val was used for every choice across about 10 configs, so val is optimistic. It is roughly
the size of our 3-point noise threshold, and the test seed spread (±1.5) is twice the val spread.

## Test per-class F1

| Class | Test clips | Test F1 (mean ± std) | Val F1 (mean) |
|-------|:----------:|:--------------------:|:-------------:|
| lofted | 306 | 0.775 ± 0.030 | 0.777 |
| defensive | 86 | 0.720 ± 0.054 | 0.760 |
| flick | 134 | 0.696 ± 0.016 | 0.790 |
| down_the_wicket | 127 | 0.693 ± 0.062 | 0.653 |
| hook | 76 | 0.622 ± 0.036 | 0.704 |
| late_cut | 43 | 0.520 ± 0.088 | 0.521 |
| square_cut | 49 | 0.506 ± 0.034 | 0.611 |
| pull | 73 | 0.468 ± 0.058 | 0.540 |

## Test confusion matrix (mean over 3 seeds; rows = true, columns = predicted)

| True \ Pred | defensive | dtw | flick | hook | late_cut | lofted | pull | square_cut |
|-------------|:---------:|:---:|:-----:|:----:|:--------:|:------:|:----:|:----------:|
| defensive | **57.3** | 0.7 | 20.0 | 0.0 | 6.0 | 0.7 | 1.0 | 0.3 |
| down_the_wicket | 0.0 | **85.3** | 1.3 | 1.7 | 3.3 | 32.3 | 1.7 | 1.3 |
| flick | 10.7 | 1.3 | **95.7** | 0.3 | 4.7 | 16.3 | 1.7 | 3.3 |
| hook | 0.0 | 0.0 | 2.3 | **49.7** | 0.7 | 5.0 | 15.0 | 3.3 |
| late_cut | 4.7 | 0.7 | 4.7 | 0.0 | **22.3** | 1.7 | 0.7 | 8.3 |
| lofted | 0.0 | 29.0 | 10.7 | 8.7 | 3.0 | **237.0** | 13.3 | 4.3 |
| pull | 0.0 | 1.7 | 3.7 | 17.0 | 0.3 | 8.0 | **34.3** | 8.0 |
| square_cut | 0.7 | 0.3 | 2.7 | 6.3 | 2.3 | 4.7 | 5.7 | **26.3** |

Top confusions (mean per seed):

| True → predicted | Clips |
|------------------|:-----:|
| down_the_wicket → lofted | 32.3 |
| lofted → down_the_wicket | 29.0 |
| defensive → flick | 20.0 |
| pull → hook | 17.0 |
| flick → lofted | 16.3 |

Per-seed matrices are in `docs/eval/final_centre_crop*_test.txt` and `.png`.

## How we got here

| Stage | Val acc | What changed |
|-------|:-------:|--------------|
| Pose BiLSTM, leak-free split (`split_by_video`) | 41.7 % | the original pose features |
| Pose without hand features (`no_hands`) | 44.4 % | hands were present in only 1.5 % of frames |
| Frozen EfficientNet-B0 frame features (`frames_effnet`) | 66.3 % | images instead of pose |
| + input/frame dropout, + flip | 66.9 %, 67.0 % | ties: no measurable effect |
| + pose-box batter crop (`frames_crop`, 3 seeds) | 71.0 % ± 0.5 | +4.6 over flip |
| Centred square crop instead (`centre_crop`, 3 seeds) | 71.4 % ± 0.8 | tie with the pose box; simpler, so chosen |

The crop gain came from removing the 896×540 → 224×224 squash and trimming the frame sides, not from finding the
batter. A plain centred square matched the pose box.

## Product wrapper: `predict_shot` and the confidence threshold

`coaching/shot_classifier.py` provides `predict_shot(video_path)`, which returns the top-1 shot, its confidence and
the top-2 shots. It runs the frozen seed-42 `centre_crop` model on the raw video. On 3 val clips it matches the
cached-feature probabilities to within 6e-7.

The threshold was chosen on **val**: the lowest top-1 confidence at which precision (accuracy of the clips at or
above the threshold) is at least 85 %. **Test** was then reported once at that fixed threshold, with no tuning.
Script: `scripts/shot_confidence_threshold.py`. Per-clip predictions are in
`docs/eval/final_centre_crop_{val,test}_predictions.csv`.

| Seed 42 | Val (894) | Test (894), reporting only |
|---------|:---------:|:--------------------------:|
| Top-1 accuracy | 71.3 % | 66.7 % |
| Top-2 accuracy | 81.1 % | 77.7 % |
| Threshold (chosen on val) | **t = 0.945** | same |
| Precision at t | 85.9 % | **72.9 %** |
| Coverage at t | 7.9 % (71 clips) | **5.4 %** (48 clips) |

Val precision vs coverage at round thresholds:

| Threshold | Precision | Coverage |
|-----------|:---------:|:--------:|
| 0.5 | 74.2 % | 90.9 % |
| 0.7 | 76.8 % | 75.2 % |
| 0.8 | 77.9 % | 52.1 % |
| 0.9 | 80.4 % | 22.8 % |

**The confidence scores aren't well calibrated.** Precision rises only slowly with confidence. Reaching 85 % on
val takes a threshold so high that just 8 % of clips pass, and the 85 % doesn't hold on test (72.9 % over 48
clips). Most high-confidence clips are hook, late_cut and square_cut. Almost no lofted or flick clips ever pass
the threshold.

For the product, this means:
- The automatic shot tag will rarely be confident enough, so the user will usually pick the shot.
- Top-2 at 78–81 % is good enough to offer the two most likely shots as a one-tap choice.
- The model has **no drive class**: cover and straight drive were dropped from training. A front-foot drive
  can't be auto-tagged at all.
- All these numbers are on broadcast footage. On side-on phone clips the classifier is out of distribution,
  and its confidence will be even less reliable.

Calibrating the scores (for example temperature scaling on val) would change how the frozen model is used, so it
isn't done here.

## Main limitations

- **Single dataset.** All results are on CricShot10k broadcast clips, split by source video. Videos from the same
  match, broadcaster or ground can still fall on both sides of the split, and nothing has been tested on other
  footage.
- **Lofted vs down_the_wicket is a direction ambiguity, not a footwork class.** The blind audit found a visible
  step-out in only 8 of 62 `down_the_wicket` clips, and in 0 of 20 random ones. The class is most likely a lofted
  hit straight down the ground. It is still the largest error on test (about 61 clips per seed across both
  directions). The dataset README doesn't define the classes, so this is unconfirmed.
- **Crops include the bowler.** Clips start on a wide bowler-end shot, where the batter is tiny, and the
  broadcast camera then zooms in on the batter. This is a continuous zoom of about 1.7–2.1×, not a cut as first
  described. Both the pose-box crop and the centre crop contain the bowler early in the clip. In the pose box
  this happens because the union covers the bowler that MediaPipe often tracks there.
- **The test set was not completely untouched before this read.** These are the earlier contacts:
  - The pose model `split_by_video` (exp 1) was evaluated on this grouped test set (40.6 %).
  - Its test-set errors produced an early 65-clip audit list, which was set aside unused
    (`docs/eval/lofted_vs_dtw_exp1_test.csv`).
  - The two handcrafted baselines (exp 9a/9b) also printed grouped-test accuracy.

  None of these fed into a frame-model decision, but the set has been seen before.
- **Heavy overfitting.** Train accuracy reaches 97–100 % while val sits near 71 %. The frozen backbone sees only 1
  s clips, and most clips have just 24 frames.
- **Small classes are noisy.** late_cut (43 test clips) and square_cut (49) vary by up to ±0.09 F1 between
  seeds.

## Next steps

1. **Settle the lofted/DTW definition.** Get the class definition from the CricShot10k paper or the authors.
   If DTW is a direction label, either merge it into lofted, or keep it and add a direction cue such as ball
   trajectory after contact. Any merge changes the task, so it needs a fresh test set or a clearly labelled new
   evaluation.
2. **Zoom-aware batter crop** (see the future ideas in `docs/experiments.md`): estimate the broadcast zoom per
   frame and crop the batter at a constant scale.
3. **Reduce overfitting with capacity used well:** fine-tune the last EfficientNet blocks, or use a temporal
   video backbone, on centre crops. This needs a GPU to be practical.
4. **External validity:** evaluate on non-CricShot10k footage before claiming general performance.
5. **Don't use this test set for model selection again.** Any further comparison needs val, cross-validation,
   or a new held-out set.
