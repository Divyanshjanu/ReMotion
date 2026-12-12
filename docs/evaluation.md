# Evaluation and engineering decisions

1. Knee angle methods: 2D vs stereo depth vs MediaPipe world 3D (below), and an angle
   check of all four of us against a phone level (1b)
2. Coral Edge TPU vs Pi CPU in the live loop, and live-loop benchmarks on the Pi (2b)
3. From a supervised classifier to a contrastive encoder with physio reference reps
4. Rep cutter settings, rep counting against a hand count, and known gaps

Numbers last updated 2026-12-11 (recordings of all four team members, Dec 10-11).

Each section gives the measured numbers and what the code does now. The "Analysis"
parts are left for the team to write (course rule: no AI assistance in the analysis
of results).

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

## Analysis

_To be written by the team. Course rule: no AI assistance in the analysis of results._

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
- This comparison has no ground truth: "realistic" is judged against typical squat
  ranges. A comparison against a phone level for all four of us followed on
  Dec 10-11 (section 1b).

Raw data: `data/raw/compare_20261127_192059.csv` (front) and
`data/raw/compare_20261127_192352.csv` (45 degrees).

# 1b. Angle check against a phone level (Dec 10-11)

**Script:** `python -m experiments.angle_check` (report: [angle_check.md](angle_check.md))
**People:** aradhya, aseem, divyansh, mirza. **Side:** left. **Camera:** OAK-D Pro on the Mac.
**Poses per person:** knee 4 (straight, about 135, 110 and 90 deg, holding a chair);
shoulder abduction 4 (arm out at about 30, 60, 90 and 120 deg).
**Reference tool:** phone level (iPhone Measure app) held flat on the thigh and shin, or on
the upper arm; the knee reference is computed from the thigh and shin tilts.
Error = ReMotion - reference. 95% limits = mean error +/- 1.96 x SD (Bland-Altman).

| Joint | Method | Poses | MAE (deg) | Mean error | 95% limits |
| --- | --- | --- | --- | --- | --- |
| knee | 3D | 16 | 5.7 | -0.8 | -15.7 to +14.1 |
| knee | 2D | 16 | 5.8 | -1.1 | -14.8 to +12.6 |
| shoulder_abduction | 3D | 16 | 7.0 | +1.5 | -16.3 to +19.3 |
| shoulder_abduction | 2D | 16 | 8.6 | +6.2 | -13.0 to +25.4 |

Recording notes (facts from the session, kept for the analysis):

- Poses where a phone reading did not fit the pose were thrown away at the prompt and
  measured again; one wrongly typed knee reading (aseem, straight knee) was deleted
  and measured again; aseem's shoulder pose 1 was measured twice and the first value
  deleted.
- The phone sits on the skin surface, not on the bone.
- A phone level is itself only accurate to a few degrees.

## Analysis

_To be written by the team. Course rule: no AI assistance in the analysis of results._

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
| Rep encoder + all checks, Pi CPU (live game) | about 6 ms / rep | `play.py --headless` prints it; 4.0 - 6.1 ms seen on the Pi (section 2b) |
| Whole live loop (camera + MediaPipe pose + game) | 5.5 - 6.8 fps | measured with stereo depth still on (before it became optional) |

**Facts behind the decision:**

- Same 1D-CNN on the same Pi: 0.25 ms per rep on the CPU, 0.93 - 1.05 ms on the Coral
  (USB 2 cable). The 1 ms and the 6 ms rows are different models and are not compared.
- A rep is judged once per rep (about every 2 s in our recordings).
- The rep encoder has not been compiled for the Edge TPU.
- The 1D-CNN runs fully on the Edge TPU (6 of 6 operations) with 100% agreement with
  the CPU, after three fixes listed in coral.md.

**Analysis:** _To be written by the team. Course rule: no AI assistance in the analysis of results._

# 2b. Live loop on the Raspberry Pi 4 + OAK-D (Dec 9-11)

Measured with `python -m experiments.play --headless` (stereo depth off, browser preview
on). fps is printed by the game loop; "judging" is the rep encoder plus all checks.

| What | Value | When / notes |
| --- | --- | --- |
| Live loop, classic Climb game | 6.6 fps | Dec 9, arm raise |
| Live loop with an arcade game (game drawn next to the camera image in the preview) | 5.2 - 5.3 fps | Dec 9 and Dec 11, Laser dodge and Lightning mage |
| Judging one rep, Pi CPU | 4.4 - 6.1 ms | 6.0 ms (Dec 9, arm raise), 4.4 ms (Dec 9, squat), 6.1 ms (Dec 11, squat), 5.8 ms (Dec 11, arm raise) |
| Drawing one arcade game frame | about 1.3 ms | Mac, off-screen test render |
| Loading the arcade sprites | 0.5 s (Laser dodge), 2.1 s (Lightning mage) first run; 0.07 s from the cache | Mac; not measured on the Pi |
| Session upload to Azure (`POST /sessions`) | about 0.5 s | Dec 9, warm container |
| First upload after the container was idle | timed out at 5 s | Dec 9; upload timeout raised to 20 s (cold start) |

**Analysis:** _To be written by the team. Course rule: no AI assistance in the analysis of results._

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

The same evaluation with all four of us (Dec 11, 4 people, 423 samples; 30 epochs,
no early stopping on the test person, 5x augmentation, class weights;
[person_eval.md](person_eval.md)):

| Method | Accuracy | Macro F1 |
| --- | --- | --- |
| Two-threshold rule | 83.2% | 0.61 |
| 1D-CNN | 80.1% | 0.63 |
| LSTM | 83.5% | 0.71 |

| Method | aradhya (204) | aseem (61) | divyansh (31) | mirza (127) |
| --- | --- | --- | --- | --- |
| Rule: accuracy / macro F1 | 87.3% / 0.62 | 75.4% / 0.43 | 58.1% / 0.44 | 86.6% / 0.56 |
| 1D-CNN | 88.7% / 0.63 | 42.6% / 0.40 | 67.7% / 0.52 | 87.4% / 0.61 |
| LSTM | 94.6% / 0.89 | 37.7% / 0.36 | 67.7% / 0.56 | 91.3% / 0.77 |

(Numbers in brackets: test samples per person.)

**Analysis:** _To be written by the team. Course rule: no AI assistance in the analysis of results._

A classifier also needs new recordings and new training for every exercise.

**Now:** a rep encoder (`model/embedding.py`) with the same Conv -> BatchNorm -> ReLU
backbone, trained with a supervised contrastive loss on IntelliRehabDS (2,577 reps,
30 people incl. 15 patients, 9 exercises, Kinect mapped to MediaPipe's 33 points in
`model/intellirehab.py`). The physio records 3 correct reference reps per patient and
exercise (`experiments/record_reference.py`); each new rep is judged by its distance
to the nearest reference rep (`model/reference.py:RepJudge`).

**Result** (`python -m model.template_eval`; AUC = chance that an incorrect rep gets a
larger distance than a correct one). Two full runs of the same code: on the Mac
([template_eval.md](template_eval.md)) and on Azure Container Instances
([cloud run report](../cloud_runs/runs/20261209-030544/template_eval.md), see [cloud.md](cloud.md)).

| Test | DTW on raw reps | Contrastive encoder, Mac run | Contrastive encoder, Azure run |
| --- | --- | --- | --- |
| IntelliRehabDS, people not in training (5 folds by person) | 0.76 | **0.84** (95% CI 0.76-0.89) | **0.84** (95% CI 0.76-0.90) |
| Exercise left out of training as well | 0.67 | **0.78** (95% CI 0.56-0.87) | **0.77** (95% CI 0.53-0.88) |
| Our squats (no squat, none of us and no OAK-D in training), 2 people | 0.83 | **0.86** | **0.89** (95% CI 0.84-1.00) |

Fitted live threshold: 0.508 (Mac run, in use), 0.525 (Azure run). The test set of the
second row has 100 reps (23 bad).

Our recordings with all four of us (Dec 11, `python -m model.template_eval --skip-public`:
saved encoder and threshold, IntelliRehabDS part not rerun; bad = incorrect or cheat;
[template_eval.md](template_eval.md)):

| Exercise | Method | AUC | 95% interval | Balanced accuracy | Test reps (bad) |
| --- | --- | --- | --- | --- | --- |
| Arm raise | euclid | 0.98 | 0.92-1.00 | - | 73 (41) |
| Arm raise | dtw | 0.95 | 0.87-1.00 | - | 73 (41) |
| Arm raise | contrastive encoder | 0.92 | 0.86-0.98 | 0.51 | 73 (41) |
| Squat | euclid | 0.76 | 0.71-0.92 | - | 106 (68) |
| Squat | dtw | 0.78 | 0.72-0.97 | - | 106 (68) |
| Squat | contrastive encoder | 0.78 | 0.70-0.95 | 0.68 | 106 (68) |

Balanced accuracy uses the live threshold 0.508 (fitted on IntelliRehabDS only).

**Analysis:** _To be written by the team. Course rule: no AI assistance in the analysis of results._

**What these numbers do not show:**

- The reference is each person's own first 3 correct reps, so the encoder checks
  consistency with that person, not an absolute standard.
- The live distance threshold (0.508, stored in `rep_encoder.json`) is fitted on
  all 30 IntelliRehabDS people with the final encoder: it was not checked on held-out
  people. Inside the cross-validation it is fitted on the training people only.
- Encoder settings (temperature 0.1, 30 epochs, 3 reference reps) were chosen after
  looking at results on the same 5 folds; there is no separate nested validation.
- Training features and live features differ in a few ways: face points and heels
  are copies of the Kinect head and ankles, Kinect runs at 30 fps and the Pi at about
  6 fps, and the trunk lean is calibrated live but not in IntelliRehabDS.


# 4. Rep cutter settings and known gaps

A rep only counts if the exercise's own angle passes `rep_threshold` and its best angle
lies between `min_peak` and `max_peak` (`therapy/exercises.py`); anything else is
listed as "ignored" (Streamlit app, `POST /analyze`).

| Exercise | rep_threshold | min_peak | max_peak |
| --- | --- | --- | --- |
| Squat (knee angle, lower = deeper) | 160 | 155 | 25 |
| Sit to stand | 120 | 140 | 185 |
| Side leg raise | 12 | 16 | 70 |
| Arm raise | 30 | 40 | 150 |

Squat changes and the recording that drove them (`squat_aradhya_20261128_221828.csv`,
target 80 deg, verdicts from the deployed API):

- `max_peak` 40 -> 25: two cheat reps reached 38.4 and 36.3 deg and were being dropped.
- `min_peak` 150 -> 155.
- Result with these settings: correct 8 of 8 correct, incorrect 8 of 8 incorrect;
  cheat-labelled reps: 7 cheat, 1 form, 1 ignored.

Known gap: a forward lean with almost no knee bend (best knee angle 156.8 deg in that
recording) is outside the plausible range, so it is ignored instead of being flagged as
a cheat. The cheat check only runs on reps the cutter accepts.

## Rep counting against a hand count (Dec 10-11)

`python -m experiments.count_check` ([rep_counting.md](rep_counting.md)). Every rep the
cutter finds in a recording is counted, whatever its label; a team member counted the
reps by hand during the recording.

Data preparation, the same for all six recordings: `python -m model.trim_session --head 5`
kept each recording from 5 s before its first labelled frame (set-up and practice
movements before the recording proper removed; the hand count does not include them).
Before this cut, `squat_aseem_20261210_222808.csv` gave 47 reps, 25 of them idle reps
before the first labelled frame. `squat_divyansh_20261210_235707.csv` was also cut
1 s after its last rep (`--last-rep squat`), because Q was pressed without 0.

| Recording | Exercise | Person | Hand | ReMotion | Error |
| --- | --- | --- | --- | --- | --- |
| squat_aseem_20261210_222808.csv | squat | aseem | 21 | 22 | +1 |
| arm_raise_aseem_20261210_223803.csv | arm_raise | aseem | 21 | 23 | +2 |
| arm_raise_aradhya_20261210_233137.csv | arm_raise | aradhya | 21 | 21 | +0 |
| squat_divyansh_20261210_235707.csv | squat | divyansh | 18 | 18 | +0 |
| arm_raise_divyansh_20261211_000501.csv | arm_raise | divyansh | 21 | 23 | +2 |
| arm_raise_mirza_20261211_115816.csv | arm_raise | mirza | 21 | 22 | +1 |

Total reps (hand): 123. Total absolute error: 6 (4.9% of reps). Recordings counted
exactly: 2 of 6. + = extra reps counted.

**Analysis:** _To be written by the team. Course rule: no AI assistance in the analysis of results._

## Observed on the Pi (Dec 11)

- With the OAK-D above head height and tilted down, standing straight read about 150 deg
  at the knee, below the squat `rep_threshold` of 160, so a rep never ended and nothing
  was counted. With the camera at about hip height, pointing straight ahead, reps were
  counted (reference reps 83, 79 and 82 deg).
- Recording a reference: a rep more than 25 deg from the median of the others is thrown
  away. When the first reps were shallow (131-154 deg), the one deep rep (78 deg) was
  the one thrown away.
