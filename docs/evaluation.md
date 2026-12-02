# Evaluation and engineering decisions

1. Knee angle methods: 2D vs stereo depth vs MediaPipe world 3D (below)
2. Coral Edge TPU vs Pi CPU in the live loop
3. From a supervised classifier to a contrastive encoder with physio reference reps

Each section states what the code does now and the measured numbers behind it.

# 1. Knee angle methods: 2D vs 3D evaluation

**Date:** 2026-11-27
**Camera:** OAK-D Pro, 1280x800, subpixel stereo depth, IR dots on
**Subject:** 1 person, about 10 slow bodyweight squats per recording, lean calibrated while standing
**Distance:** about 3.5–4 m (limited by the room; no tripod)

## Methods compared

| Method | How the knee angle is computed |
| --- | --- |
| 2D | MediaPipe keypoints in the flat image |
| 3D depth | 2D keypoints + OAK-D depth sampled at each joint, deprojected with camera intrinsics |
| 3D depth sm. | 3D depth with a 5-frame rolling median |
| MP world 3D | MediaPipe's learned 3D pose estimate (world landmarks) |

## Results: facing the camera (377 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 14.0 | 44.0 | 42.7 | **7.2** |
| Impossible angles (%) | 4.4 | 13.7 | 13.0 | **0.0** |
| Avg frame-to-frame jump (deg) | 7.47 | 11.42 | 8.66 | **5.89** |
| Deepest knee, 5th percentile (deg) | 34.2 | 6.5 | 7.6 | **56.4** |

## Results: body turned 45 degrees (308 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 13.0 | 41.9 | 39.1 | 16.6 |
| Impossible angles (%) | 11.5 | 13.8 | 11.1 | 9.9 |
| Avg frame-to-frame jump (deg) | 9.93 | 11.34 | 8.97 | 9.28 |
| Deepest knee, 5th percentile (deg) | 29.6 | 14.4 | 16.7 | 26.6 |

## Findings

1. **MP world 3D is the best method when facing the camera.** It has the smallest
   left/right gap, no impossible angles, the least jitter, and a realistic deepest squat.
2. **Sampling depth at 2D keypoints fails in squats.** When squatting towards the
   camera, the hips are hidden behind the thighs. The depth camera measures the closest
   surface (the front of the thigh), not the hip joint, so the 3D hip is pulled towards
   the camera and knee angles collapse (as low as 6.5 degrees). Smoothing does not fix a
   systematic error. Depth measures surfaces, not joints.
3. **A 45-degree view is worse for every method,** because the near leg hides the far
   leg. ReMotion compares both legs, so a front-facing camera is the right choice.
4. Standing still, 2D was the steadiest method; the problems only appear in the squat.

## Decision

- Camera placement: front-facing.
- Knee angles, symmetry, trunk lean and the rep features: MediaPipe world 3D
  (`vision/body.py`, `vision/pose3d.py:world_points`). Depth sampled at 2D keypoints
  (`vision/pose3d.py:landmarks_3d`) is kept only for the comparison scripts
  (`experiments/compare_2d_3d.py`, `experiments/oak_angles.py`).
- OAK-D Pro role in the live game: colour camera. Stereo depth is **off by default**
  (`vision/camera.py`, `OakSource(enable_depth=False)`), because nothing in the live
  angle pipeline uses it. `python -m experiments.play --depth-check` turns it on
  only for a user-distance check: median depth at the torso centre, shown as
  "good distance" between 1.5 and 3.0 m (`vision/distance.py`).
- Not implemented (earlier plans, not in the code): IR flood illumination / dark-room
  mode, and running pose estimation on the OAK-D's Myriad X VPU. Pose runs with
  MediaPipe on the host CPU (Mac or Raspberry Pi). The IR dot projector is only
  switched on together with stereo depth, to help stereo matching.

## Limitations

- One subject, and about 3.5–4 m distance because of room size and no tripod.
  Repeating at 2–2.5 m with a fixed stand is planned.
- No ground truth (for example a goniometer) yet, so "realistic" is judged against
  typical squat ranges. Goniometer comparison is planned.

Raw data: `data/raw/compare_20261127_192059.csv` (front) and
`data/raw/compare_20261127_192352.csv` (45 degrees).

# 2. Coral Edge TPU vs Pi CPU in the live loop

**What the code does now:** nothing in the live game (`experiments/play.py`) uses the
Coral. The rep encoder runs as float TFLite on the Pi CPU
(`model/embedding.py:Encoder` -> `model/tflite_model.py:TFLiteModel`, no Edge TPU
delegate). The squat 1D-CNN fallback also loads its float TFLite copy on the Pi
(`model/predict.py:load_classifier`).

**Measured (details in [coral.md](coral.md)):**

| Model, on the Raspberry Pi 4 | Time | Notes |
| --- | --- | --- |
| 1D-CNN squat classifier, Pi CPU float32 | 0.25 ms / rep | 331 real reps, 200 runs |
| 1D-CNN squat classifier, Pi CPU int8 | 0.25 ms / rep | |
| 1D-CNN squat classifier, Coral Edge TPU | 0.93 - 1.05 ms / rep | 100% same class as the CPU; USB 2 cable |
| Rep encoder + all checks, Pi CPU (live game) | about 6 ms / rep | `play.py --headless` prints it; 4.0 - 6.0 ms seen on the Pi |
| Whole live loop (camera + MediaPipe pose + game) | 5.5 - 6.8 fps | measured with stereo depth still on (before it became optional) |

**Why the Coral is not in the live loop:**

- For these tiny models the Coral is **slower** than the Pi CPU (about 1 ms vs
  0.25 ms for the same 1D-CNN): moving the data over USB costs more than the
  maths. The 1 ms and the 6 ms in the table are different models, so they must not
  be compared with each other.
- We judge once per rep (about every 2 s). Even 6 ms per rep is under 2% of one
  second; the frame rate is limited by MediaPipe pose on the CPU, not by our models.
- The rep encoder has not been compiled for the Edge TPU. Doing it would need the
  same int8 + per-tensor work as the 1D-CNN (see coral.md), for no measurable gain.
- The Coral work stays in the project as a verified result: the 1D-CNN runs fully
  on the Edge TPU (6 of 6 operations) with 100% agreement after three fixes.

# 3. From a supervised classifier to a contrastive encoder

**Before:** a supervised 1D-CNN classifier (idle / correct / incorrect / cheat) trained
on our own acted squat recordings (`model/train_1dcnn.py`). An LSTM was trained as
a second deep baseline on the same data, and a two-threshold rule as a simple one.

**Problem, measured** (leave-one-person-out, 2 people, 331 squat samples;
[person_eval.md](person_eval.md)):

| Method | Macro F1 on a person not seen in training |
| --- | --- |
| Two-threshold rule (knee depth, trunk lean) | 0.77 |
| 1D-CNN, pretrained on IntelliRehabDS | 0.67 |
| 1D-CNN from scratch | 0.65 |
| LSTM | 0.65 |

With this little data the deep classifiers lost to the rule, and pretraining on
arm exercises added only +0.02. A classifier also needs new recordings and new
training for every exercise.

**Now:** a rep encoder (`model/embedding.py`) with the same Conv -> BatchNorm -> ReLU
backbone, trained with a supervised contrastive loss on IntelliRehabDS (2,577 reps,
30 people incl. 15 patients, 9 exercises, Kinect mapped to MediaPipe's 33 points in
`model/intellirehab.py`). The physio records 3 correct reference reps per patient and
exercise (`experiments/record_reference.py`); each new rep is judged by its distance
to the nearest reference rep (`model/reference.py:RepJudge`).

**Result** (`python -m model.template_eval`, [template_eval.md](template_eval.md);
AUC = chance that an incorrect rep gets a larger distance than a correct one):

| Test | DTW on raw reps | Contrastive encoder |
| --- | --- | --- |
| IntelliRehabDS, people not in training (5 folds by person) | 0.76 | **0.84** (95% CI 0.76-0.89) |
| Exercise left out of training as well | 0.67 | **0.78** (95% CI 0.56-0.87, only 100 reps) |
| Our squats (no squat, none of us and no OAK-D in training) | 0.83 | **0.86** (2 people only) |

**What these numbers do not show:**

- The reference is each person's own first 3 correct reps, so the encoder checks
  consistency with that person, not an absolute standard.
- The live distance threshold (about 0.5, stored in `rep_encoder.json`) is fitted on
  all 30 IntelliRehabDS people with the final encoder: it was not checked on held-out
  people. Inside the cross-validation it is fitted on the training people only.
- Encoder settings (temperature 0.1, 30 epochs, 3 reference reps) were chosen after
  looking at results on the same 5 folds; there is no separate nested validation.
- Training features and live features differ in a few ways: face points and heels
  are copies of the Kinect head and ankles, Kinect runs at 30 fps and the Pi at about
  6 fps, and the trunk lean is calibrated live but not in IntelliRehabDS.

