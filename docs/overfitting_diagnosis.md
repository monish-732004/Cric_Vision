# Phase 1 Diagnosis — CricVision Shot Classifier

> **Corrections after Phase 2. These override the text below.**
> - **Features and checkpoint:** the analysed run used v2 features (222-dim, hidden=128), and its checkpoint is
>   `models/bilstm_8class_v2_best.pt`. It did not use v1 features or `shot_classifier_best.pt`.
> - **Leakage is not critical:** it is real (99.5 % of val clips share a source video with train), but it costs
>   only about 1–3 points of val accuracy. The predicted fall to around 30 % did not happen.
> - **Early stopping:** the restart explanation is unsupported. `elapsed_min` keeps rising across the gaps, but a
>   resume resets that timer. Stopping at epoch 54 fits `--patience 30` (best at epoch 24), though the command
>   wasn't recorded. The resume gap in the code was real and is fixed, but it probably didn't cause this.
> - **Flip does not corrupt labels:** shot names are batter-relative. See `docs/experiments.md`.
> - **Confusion matrix:** the Phase 1 deliverable was never produced. Exp 0 and 1 results are in `docs/eval/`.

**Run analysed:** `models/training_log.csv` — 54 epochs, ~63 min  
**Model:** BiLSTM (hidden=128, layers=2, bidirectional) on 27-feature pose sequences  
**Data:** CricShot10k v1 features, 8 effective classes  

---

## Findings, ranked by likely impact on val accuracy

### 1. CRITICAL — Clip-level split leakage

**File:** `scripts/split_dataset.py:70–80`

The manifest rows are individual clips named like `vid100_0.avi`, `vid100_3.avi`, `vid100_14.avi`. All three come from the same source video `vid100`. `split_dataset.py` does `train_test_split` at the **row (clip) level** without grouping by video. Clips from the same footage therefore appear in both train and val.

This is the single most likely cause of inflated val accuracy. The val set is not independent — the model has seen similar poses, lighting and player from the same video during training.

**Evidence:** Manifest sample shows `vid100_0`, `vid100_14`, `vid100_3` all label `defensive` — three clips from one video, likely split across splits.

**Fix (Phase 2):** Extract the video prefix (everything before the last `_N` suffix) and group by it before splitting. Use `GroupShuffleSplit` or manual stratified-by-group logic.

---

### 2. HIGH — Early stopping state not saved on resume → training ran ~20 extra epochs

**File:** `scripts/train.py:338`, `scripts/train.py:343–349`

`EarlyStopping` is created fresh every run:
```python
stopper = EarlyStopping(patience=args.patience)   # line 338 — counter always starts at 0
```

The checkpoint saved by `save_checkpoint()` (line 228–235) does **not** include `stopper.counter` or `stopper.best`. When training resumes via `--resume`, the counter resets to zero and patience is lost.

**Consequence:** Best val_acc was 0.4334 at epoch 24. With patience=8 the stopper should have fired at epoch 32. Instead, the gaps in `elapsed_min` (≈7-min jump at epoch 21, ≈15-min jump at epoch 36) indicate at least two restarts. Each restart re-initialized the patience counter, so training continued through epoch 54 — about 20 epochs past the true best, adding ~30 min of wasted compute and making the training curve misleading.

**Best checkpoint is actually from epoch 24**, not 54. The `shot_classifier_best.pt` is correct (saved by the `val_acc > best_val_acc` guard on line 413), but the log looks like training was still improving.

**Fix (Phase 2):** Save `stopper.best` and `stopper.counter` in the checkpoint dict. Restore them on resume.

---

### 3. HIGH — Horizontal flip augmentation with empty label remap adds label noise

**File:** `scripts/train.py:48`, `scripts/train.py:123–128`

```python
FLIP_LABEL: dict[int, int] = {}   # line 48 — always empty
```

The augmentation flips left/right joint pairs (line 124–127) but then:
```python
label = FLIP_LABEL.get(label, label)   # line 128 — no-op, label never changes
```

For directional shots this is wrong. `square_cut` is an off-side shot; after a horizontal flip it becomes an on-side shot (closer to a `hook` or `pull`). Similarly `late_cut` and `flick` have directional semantics. Applying the flip without a label remap means ~50% of those class's samples carry a geometrically incorrect label.

`lofted` (merged legside/offside) is unaffected since the classes were merged before remapping. But `square_cut`, `late_cut`, `hook`, and `pull` all have directional meaning.

**Fix (Phase 2):** Either disable horizontal flip entirely, or implement a label remap. The config already has `label_flip_map` defined — it just isn't wired into `train.py`. The relevant pairs for the current 8 classes: `square_cut ↔ (no clean mirror exists among the 8)`. **Stop and ask** before implementing — you said you want to be asked about non-obvious flip mappings.

---

### 4. MEDIUM — CoM features encode camera position, not player technique

**File:** `scripts/preprocess_cricshot10k_v2.py:139` (and v1 equivalent)

```python
com = lms.mean(axis=0)   # raw mean of all MediaPipe landmarks
```

Features 24–26 (`com_x`, `com_y`, `com_z`) are the arithmetic mean of all 33 MediaPipe pose landmarks in frame-normalised (0–1) coordinates. This encodes **where in the frame the player stands**, not anything biomechanical. It varies with camera angle, stadium, and broadcaster framing.

`PosePreprocessor.normalize_to_body()` exists and does hip-centred, torso-scaled normalization (`src/preprocessing/pose_preprocessor.py:72–99`), but it is **not called** in the v1/v2 preprocessing scripts — only in `pipeline.py` (coaching studio path).

Joint angles themselves (features 0–7) are computed via the cosine formula and are inherently scale- and translation-invariant. The problem is isolated to CoM.

**Fix (Phase 2):** Replace raw `lms.mean()` with a normalised CoM: subtract mid-hip, divide by torso length (same normalisation `normalize_to_body()` already applies). Alternatively, drop features 24–26 entirely and test whether they help or hurt.

---

### 5. MEDIUM — Extreme class imbalance after label remapping

**File:** `scripts/train.py:42–45`

After `LABEL_REMAP` merges `lofted_legside` and `lofted_offside` → `lofted`, the effective train distribution is:

| Class            | Train samples | % of total |
|------------------|:-------------:|:----------:|
| lofted (merged)  | 1 502         | 34.3 %     |
| flick            | 653           | 14.9 %     |
| down_the_wicket  | 623           | 14.2 %     |
| defensive        | 422           |  9.6 %     |
| hook             | 374           |  8.5 %     |
| pull             | 357           |  8.1 %     |
| square_cut       | 237           |  5.4 %     |
| late_cut         | 214           |  4.9 %     |

7:1 imbalance (lofted vs late_cut). Inverse-frequency class weights are applied (line 322–327), which corrects the gradient signal, but `lofted` still dominates because the model sees it 7× more often per epoch. Val accuracy on the minority classes (`late_cut`, `square_cut`) is likely near chance.

Additionally, 353 train samples (sweep, straight_drive, scoop, reverse_sweep) are silently dropped at load time — they exist in the CSV but not in `LABEL2IDX`. This is by design but means the actual train size is 4 382, not 4 735.

**Fix (Phase 2):** A balanced sampler that samples classes at equal rates (and removes the WeightedRandomSampler warning in the comment on line 319 — the comment says sampler+weights fight each other, which is correct; use only one).

---

### 6. LOW — Velocity appended at load time double-counts derivative information

**File:** `scripts/train.py:136–138`

```python
vel = np.diff(mat, axis=0, prepend=mat[:1])
mat = np.concatenate([mat, vel], axis=1)   # (90, 54)
```

The raw 27-feature matrix already contains angular velocity (features 8–15) and angular acceleration (features 16–23) computed during preprocessing (`preprocess_cricshot10k_v2.py:186–187`). `train.py` then appends `np.diff` of the entire 27-feature row — which re-computes velocity of the already-velocity features (i.e. acceleration of velocity = jerk, which is noisy), and also velocity of the CoM. The model input has redundant and noisy derivative features.

**Fix (Phase 2):** Either (a) remove the `np.diff` append and use only the pre-computed features, or (b) keep only the angular velocity of raw angles (features 0–7), not of the derivative features.

---

### 7. LOW — `motion_threshold: 0.5` defined in config but unused in preprocessing

**File:** `configs/preprocessing.yaml:12`, `scripts/preprocess_cricshot10k_v2.py` (absent)

The `motion_threshold` key appears in both config files but is never read in the v1/v2 preprocessing scripts. No frames are filtered by motion. The effect on data is zero.

---

## Bugs found (separate list)

| # | Severity | Bug | File:line |
|---|----------|-----|-----------|
| B1 | High | `EarlyStopping` state not saved/restored on `--resume` | `train.py:338, 343–349` |
| B2 | High | `FLIP_LABEL = {}` → horizontal flip augmentation applies joint mirroring but never remaps label | `train.py:48, 128` |
| B3 | Medium | CoM features (24–26) use raw frame coordinates, not body-normalised | `preprocess_cricshot10k_v2.py:139` |
| B4 | Low | Velocity of pre-computed velocity features added at load time (double derivative) | `train.py:137` |
| B5 | Info | `motion_threshold` config key has no effect — dead config | `preprocessing.yaml:12` |

> **Note on the "1.365 → 1.365 train loss" in the task description:** this was an error in my previous response summary, not a code bug. Actual train_loss was 2.156 (epoch 1) → 1.365 (epoch 54). The logging code at `train.py:385–389` accumulates loss correctly with `loss.item() * len(y)` (sample-weighted sum) divided by `ep_total` — no logging bug.

---

## Per-class confusion matrix

The best checkpoint is `models/shot_classifier_best.pt` (epoch 24, val_acc ≈ 43.4%). A per-class breakdown requires running `scripts/evaluate.py` against the val split. The script exists but must be run interactively with the checkpoint. Command:

```
python scripts/evaluate.py \
  --checkpoint models/shot_classifier_best.pt \
  --val data/processed/cricshot10k_val.csv
```

**Predicted before running:** `lofted` will have the highest recall (most training data, dominant class). `late_cut` and `square_cut` will have the lowest F1, likely < 0.30. The horizontal flip bug may cause `square_cut` to be confused with `hook`/`pull`.

---

## Proposed experiment plan for Phase 2

Run experiments strictly in this order. Fix confirmed bugs first, then one change at a time. Random seed fixed at 42 for all runs. All runs save to their own checkpoint directories.

| # | Name | Single change | Expected effect |
|---|------|---------------|-----------------|
| 0 | `baseline_clean` | Fix B1 (save patience in ckpt) + B2 (disable flip) + rerun from scratch | Clean reference: eliminates logging confusion and label noise |
| 1 | `split_by_video` | Redo split grouping by video prefix before `train_test_split` | May lower val acc (honest number). Eliminates leakage. |
| 2 | `no_com` | Drop features 24–26 from npy or zero them at load time | Should slightly reduce variance; tests whether CoM hurts |
| 3 | `norm_com` | Replace raw CoM with body-normalised CoM (hip-centred, torso-scaled) | Better than dropping if CoM carries signal |
| 4 | `no_double_vel` | Remove `np.diff` append, use 27-feature input | Cleaner input; tests whether double-derivative hurts |
| 5 | `balanced_sampler` | Replace class-weighted loss with balanced sampler (keep loss unweighted) | Improves minority-class recall at possible majority-class cost |
| 6 | `dropout_05` | Increase dropout 0.3 → 0.5 | Reduces overfitting gap |
| 7 | `window_45` | Pad/truncate to 45 frames (1.5 s) and re-run | Tests whether 90 frames pads too much dead time |
| 8 | `handcrafted_baseline` | Summarise angles/velocities per window → logistic regression | If matches neural model, bottleneck is features not architecture |

**Note:** experiment 1 (`split_by_video`) should run immediately after experiment 0. If it lowers val acc significantly (e.g. 43% → 30%), that confirms leakage was a major driver and the remaining gap needs more/better data, not more regularisation.
