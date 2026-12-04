# Pose model comparison plan: MediaPipe (lite / full / heavy) vs RTMPose

Status (2026-11-13):
- **Installed:** `rtmlib` 0.0.16, for **internal testing only**, with the 26-keypoint (Halpe-26, body + feet)
  model.
- **Smoke-tested:** on one CricShot10k clip (below).
- **Still to do:** the comparison itself waits for phone clips.
- **Not used by CoachMe:** `coaching/pose.py` still uses MediaPipe only.

> **Licence warning: read before any switch.** Some of RTMPose's training data is **research-only**, so
> commercial use must be checked (with a lawyer) before CoachMe ships anything that runs RTMPose.
> - The Halpe-26 model was trained on the "body7" mix: COCO, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe
>   and PoseTrack18, several of which are research or non-commercial only.
> - The person detector rtmlib downloads (YOLOX) was trained on Human-Art, whose terms also need checking.
> - The rtmlib code and the released weights are Apache 2.0. The training-data question is separate.
>
> MediaPipe (Apache 2.0 model card) remains the clean option until this is resolved.

## Smoke test (2026-11-13): it installs and runs

`py -3 scripts/rtmpose_smoke_test.py [clip] [--mode balanced|lightweight] [--det-every N]`
- **Clip:** `CricShot10k …/Defensive/vid100_0.avi`, 24 frames, 896×540, broadcast.
- **Computer:** this PC, CPU only. Background apps were running, so treat the speeds as rough.

| Model | Pose found | All key joints\* | ms/frame |
|---|---|---|---|
| MediaPipe lite (current) | 83.3% | 83.3% | 33–34 |
| RTMPose-m Halpe-26 + YOLOX-m detector, every frame | 100% | 100% | ~3,200 |
| same, detector every 10th frame | 100% | 100% | ~480 |
| RTMPose-s Halpe-26 + YOLOX-tiny ("lightweight"), every frame | 100% | 100% | ~960 |
| same, detector every 10th frame | 100% | 100% | ~190 |

\* Nose, shoulders, wrists, hips, knees, ankles, big toes and heels above the confidence threshold (0.3 RTMPose,
0.5 MediaPipe visibility). These thresholds aren't equivalent, so this is a sanity check, not accuracy.

**What the slowness comes from.** Timing the parts separately:
- **Pose model:** about **40 ms per person** with 4 threads.
- **YOLOX-m person detector:** 470–860 ms per frame.
- **Number of people:** on this broadcast clip there are about 4 per frame (batter, keeper, umpire, fielders),
  and rtmlib poses every one.

For CoachMe it would only need to:
- detect the batter once, or every N frames;
- pose one box.

That should bring RTMPose-m to roughly 50–100 ms/frame, which is still to be measured. rtmlib also uses
onnxruntime's default thread count, which was slower than 4 threads here.

**Model files (downloaded on first run to `~/.cache/rtmlib/hub/checkpoints/`):**
- `rtmpose-m … halpe26 … .onnx`: 55.7 MB
- `rtmpose-s … halpe26 … .onnx`: 22.8 MB
- `yolox_m … humanart … .onnx`: 101.4 MB
- `yolox_tiny … humanart … .onnx`: 20.3 MB

Two corrections to the estimates below: the detector is YOLOX (not RTMDet-nano), and YOLOX-m is about 100 MB,
not 5 MB.

**Choosing the batter.** RTMPose returns every person in the frame, so we need a rule for which one is the
batter. Choose the most central box, the largest box, or the box that tracks the previous frame. MediaPipe has
the same issue (its person-switch guard).

## Why

- Every CoachMe metric depends on the pose. Today it's MediaPipe lite.
- The bat, the pads and the netting hide the wrists, knees and ankles at exactly the moments we measure.
- Your notes on the TU Delft thesis (2025) give MediaPipe about 0.50 vs HRNet about 0.65 OKS, and about 0.25
  vs 0.55 for occluded joints. These are **unverified**, because the thesis couldn't be fetched (see
  [research_findings.md](research_findings.md) §8).
- Our own run on 8 broadcast clips, from `scripts/compare_pose_models.py`:

  | Model | Speed | Pose found | Jitter |
  |---|---|---|---|
  | Lite | 37 ms/frame | 92.7% of frames | 0.074 |
  | Full | 43 ms/frame | 95.3% | 0.063 |
  | Heavy | 89 ms/frame | 95.8% | 0.060 |

  That run was on broadcast footage, not phone clips.

## Candidates

| Model | Keypoints | Feet (heel / toe)? | Licence |
|---|---|---|---|
| MediaPipe Pose lite / full / heavy (installed) | 33 | yes | Apache 2.0 (model card) |
| RTMPose-m, body (COCO-17) | 17 | **no**: no heels or toes, and our stride and foot metrics need them | code Apache 2.0, weights see below |
| RTMPose-m, Halpe-26 (body + feet) | 26 | yes (heels, big and small toes) | same |
| RTMPose-l, Halpe-26 | 26 | yes | same |

The Halpe-26 models are the fair comparison, because CoachMe uses the heels and toes.

## What RTMPose needs (approved and installed 2026-11-13, internal testing only)

**Recommended route: `rtmlib`.** It runs RTMPose and its person detector as ONNX models, without the full
OpenMMLab stack.
- **Packages:**
  - `pip install rtmlib` (0.0.16, pure Python, Apache 2.0);
  - `onnxruntime` (**already installed**, 1.31.1, with Python 3.14 wheels);
  - `opencv-python` and `numpy` (already installed).
- **Models:** downloaded once from OpenMMLab's servers on first use. Measured sizes:
  - YOLOX-m person detector: 101.4 MB (YOLOX-tiny 20.3 MB);
  - RTMPose-m Halpe-26: 55.7 MB (RTMPose-s 22.8 MB).

  The earlier estimate of an RTMDet-nano detector at about 5 MB was wrong; rtmlib uses YOLOX.
- **Windows:** supported, running on the CPU through onnxruntime. No compiler or CUDA needed.
- **Speed:** expect RTMPose-m to be in the same range as MediaPipe heavy on CPU. This is to be measured.

**Not recommended: the full MMPose stack** (`mmengine`, `mmcv`, `mmdet`, `mmpose`).
- `mmcv` needs compiled extensions.
- Prebuilt Windows wheels exist only for specific torch and CUDA versions, and almost certainly not for
  Python 3.14 with our CPU-only torch.
- It would mean a separate Python 3.10/3.11 environment. Only worth it for fine-tuning RTMPose on our own
  labelled frames later.

**Licence caveat for selling.** The RTMPose code and released weights are Apache 2.0. However, the body models
are trained on a mix of public datasets (COCO plus others such as AI Challenger, CrowdPose, MPII and Halpe),
some of which are research-only. Whether that affects commercial use of the weights is a grey area: check it
with a lawyer before shipping RTMPose. MediaPipe's models come with Google's Apache 2.0 model card, which is
the cleaner position today.

## Test set (phone clips, after collection starts)

- 40–60 side-on phone clips filmed with the protocol: drive and defensive first, then other shots as they
  come in. Mix delivery types, players, lighting, and net vs open ground.
- **Ground truth:** hand-label about 300 frames with a free tool such as CVAT or Label Studio, run locally.
  - Focus on the frames that matter: stance, front-foot landing, contact and finish.
  - Label the 17 COCO body joints plus heels and toes.
- **Occlusion tags per joint:** visible, hidden by the bat, hidden by pads or the body, or behind netting.

## Measurements

| Measure | How | Why it matters |
|---|---|---|
| **Detection rate** | % of frames with a pose; % of key frames (contact, landing) with all key joints above confidence | The guard rejects clips with more than 20% low-visibility frames |
| **Jitter** | Frame-to-frame acceleration of each joint while the batter is still (stance), in torso lengths | Noise inflates head stillness and finish balance |
| **Accuracy** | PCK@0.1 torso length and OKS against the hand labels: overall, per joint, and **per occlusion tag** | The bat, pads and netting are the real failure cases |
| **Metric agreement** | The CoachMe metrics (head over knee, knee angle, stride and so on) from each model vs metrics computed from the hand labels; mean absolute error and ICC | What actually reaches the player |
| **Guard pass rate** | % of protocol-compliant clips each model lets through | Fewer false rejections |
| **Speed** | ms/frame on this PC's CPU; peak memory | Server cost per clip |

## Decision rule (proposed)

Switch from MediaPipe lite only if the new model:
1. improves PCK on occluded joints by **at least 10 points**;
2. improves metric agreement on head over knee and stride; and
3. stays under about 150 ms/frame on CPU.

Otherwise choose between MediaPipe full and heavy using the same table. The model is already a setting
(`coaching/settings.yaml → pose_model`), so switching is a one-line change plus re-running the guard thresholds.

## Steps

1. ~~You approve `pip install rtmlib`.~~ Done 2026-11-13; models downloaded; smoke test above.
2. Add an `rtmpose` option to `coaching/pose.py`, mapping Halpe-26 onto the 33-point layout CoachMe uses, with
   NaN for points it doesn't have.
3. Extend `scripts/compare_pose_models.py` with accuracy against the hand labels and the metric-agreement
   columns.
4. Run it on the phone test set. Report the table and the decision.
