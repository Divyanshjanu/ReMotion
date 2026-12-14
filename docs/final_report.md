# ReMotion: Final Project Report

COSC 41001 (Advanced Neural Networks: Deep Learning for Spatial Analysis) and INFT 41000
(Deploying AI Systems), Durham College, December 2026.

Team: Divyansh Janu, Mirza Mustafa Ali Khana, Aseem Syed, Aradhya Marya.
Repository: https://github.com/Divyanshjanu/ReMotion

Course rule: the analysis of results (section 7) and the reflections are the team's own
writing. Places still to be written by the team are marked [TEAM TO WRITE].

## 1. Project objective, CV task and scope

**Objective.** Let a patient do physio-prescribed exercises at home while a camera checks every
rep against reference reps that the physiotherapist recorded with that patient, turns the
exercise into a game, and gives the physio numbers (never video) about each session.

**Computer vision task.** Pose tracking + temporal rep-quality classification:

1. MediaPipe Pose (pretrained, frozen) tracks 33 body points in 3D (world landmarks) on each
   colour frame from the OAK-D Pro.
2. Each frame becomes 102 features: knee angles, calibrated trunk lean, and the 33 points
   centred on the hips and scaled by shoulder width (`model/dataset.py`).
3. A rep cutter turns the stream of the exercise's own angle into reps of 30 frames
   (`model/reference.py:RepSegmenter`).
4. Each rep is checked in order: cheat (trunk lean or shoulder twist beyond the reference),
   form (a contrastive 1D-CNN encoder maps the rep to 64 numbers; farther than 0.5075 from the
   nearest physio reference rep = form off, and the most different body part is named), range
   (the rep's best angle against the level's target).

| In scope | Out of scope |
| --- | --- |
| Squat, sit to stand, side leg raise, arm raise to the side (`therapy/exercises.py`); recordings and evaluation for squat and arm raise | Diagnosis or any clinical decision |
| One person, front view, one OAK-D Pro | Several people; side or back views |
| Rep counting, a verdict per rep, a coach message, games | Recording or storing video |
| A physio reference recorded once per patient and exercise | A clinician-validated threshold per exercise or patient |
| Cloud API and web app, session history, screening views (Clinical insights, 3D Ghost Replay) | Pose estimation on the OAK-D's own chip |

## 2. Hardware and cloud architecture

| Part | Role |
| --- | --- |
| OAK-D Pro | Colour camera; stereo depth only as an optional distance hint (`--depth-check`) |
| Raspberry Pi 4 (8 GB) | Home device: MediaPipe pose, rep cutter, TFLite encoder on the CPU, game; headless with a browser preview at `http://remotion.local:8080` |
| Coral USB Edge TPU | Benchmark of the 1D-CNN on the Edge TPU (`experiments/coral_benchmark.py`); not in the live loop (section 4 and 7) |
| MacBook Air M3 | Recording, training, evaluation, MLflow |
| Azure Container Apps | FastAPI API (`remotion-api`) and Streamlit app (`remotion-app`), scale to zero |
| Azure Container Registry | Images tagged with the Git commit, pushed by GitHub Actions |
| Azure Blob Storage | Session summaries (container `sessions`), raw recordings backup (container `training`) |
| Azure Container Instances | One cloud training and evaluation run (run 20261209-030544) |

Camera placement found on the Pi: hip height, pointing straight ahead, whole body in view.
With the camera above the head and tilted down, standing read about 150 deg (below the squat's
160 deg rep threshold) and no rep closed.

## 3. Dataset gathering and preprocessing

**IntelliRehabDS** (Miron et al., 2021, CC BY 4.0): Kinect skeletons of 30 people (15
patients), 9 rehab gestures, 2,577 reps labelled correct / incorrect. `model/intellirehab.py`
maps Kinect's 25 joints to MediaPipe's 33 points (face points and heels are copies of the
Kinect head and ankles). Used to pretrain the 1D-CNN and to train the contrastive encoder.

**Our OAK-D dataset** (`data/raw/`, not in Git; backup in Azure Blob): all four team members,
recorded with `experiments/record_session.py`, each rep labelled live while recording
(correct / incorrect / cheat; idle between reps):

| Recording | People | Date |
| --- | --- | --- |
| Squat | Aradhya (2 sessions), Mirza | Nov 28 |
| Squat | Aseem, Divyansh | Dec 10 |
| Arm raise to the side (left arm) | Aradhya, Aseem, Divyansh, Mirza | Dec 10-11 |
| Knee and shoulder angle check against a phone level | all four | Dec 10-11 |

Preprocessing: features as in section 1; reps cut by the rep cutter and resampled to 30
frames; setup time before the first rep cut with `model/trim_session.py --head 5` on all six
Dec 10-11 recordings (one `--last-rep` cut where recording was stopped without the end key).

**Angle check protocol** (`experiments/angle_check.py`, `docs/recording_day.md` section 3;
no goniometer, so a phone level app is the reference): the person holds each pose with the
trunk upright (knee: straight, about 135, 110 and 90 deg; shoulder abduction: about 30, 60, 90
and 120 deg); one person lays the phone's long edge along the thigh and shin, or the upper arm,
and reads the tilt from horizontal; the laptop person types it in; the script turns the
readings into the joint angle and stores it next to ReMotion's 3D and 2D angle.

**Rep counting ground truth:** reps counted by hand during each recording (123 reps over 6
recordings).

## 4. Model selection, training and deployment optimizations

| Model | What | Where |
| --- | --- | --- |
| Two-threshold rule | Knee depth + trunk lean; simple baseline | `model/evaluate.py` |
| 1D-CNN classifier | Conv -> BatchNorm -> ReLU blocks, idle / correct / incorrect / cheat on our squats; from scratch or with conv layers pretrained on IntelliRehabDS (18 classes) | `model/train_1dcnn.py`, `model/pretrain.py` |
| LSTM | Second deep baseline on the same data | `model/evaluate.py` |
| Contrastive rep encoder (in use) | Same conv backbone, supervised contrastive loss (temperature 0.1, 30 epochs) on IntelliRehabDS, 64-number embedding; judged by distance to the nearest of 3 physio reference reps; threshold fitted on IntelliRehabDS | `model/embedding.py`, `model/reference.py` |

Evaluation: leave one person out for the classifiers; 5 folds by person, a left-out exercise,
and our own recordings for the encoder (`model/template_eval.py`); the same evaluation was also
run on Azure Container Instances. Every run is logged to MLflow (`model/tracking.py`).

Deployment optimizations:

- **TFLite** float32 and int8 (`model/export_tflite.py`): the Pi runs the encoder without full
  TensorFlow.
- **Coral Edge TPU:** the 1D-CNN layout was changed to BatchNorm before ReLU so all 6 of 6 ops
  compile to the TPU with 100% same answers; measured 0.93 - 1.05 ms per rep on the TPU vs
  0.25 ms on the Pi CPU (USB 2 transfer and invoke overhead for one small rep at a time), so the
  live loop stays on the CPU ([coral.md](coral.md)).
- **Live loop:** stereo depth off by default; headless mode with a browser preview; arcade game
  sprites drawn once and cached as PNG; after code review, panels, shadows and overlays are
  reused instead of created every frame.

## 5. MLOps, Agile workflow and testing

| Practice | How |
| --- | --- |
| Git and pull requests | One branch per change; merged by pull request after CI; teammate review (PR #22: changes requested, fixed with 6 new tests, re-reviewed, approved) |
| CI | `.github/workflows/ci.yml`: all tests, then Docker build + container smoke test |
| CD | `.github/workflows/deploy.yml`: API/app image and training image built, smoke-tested and pushed to Azure Container Registry with the commit tag; apps updated to that tag |
| Experiment tracking | MLflow run for every training and evaluation script |
| Containers | `Dockerfile` (API + app), `Dockerfile.train` (cloud training), `docker-compose.yml` |
| Serving | FastAPI (`service/`), Streamlit (`app/streamlit_app.py`) |
| Agile workflow | Sprints of 3 weeks; no formal Scrum Master or Product Owner roles. Check-ins by video call and on recording days together; tasks agreed and tracked in the team group chat. Plan (proposal): Oct 21 proposal, Nov 3 pitch and hardware approval, Nov 17 live 3D skeleton + rep counting + dataset, Nov 28 classifier + game + cloud dashboard, Dec 5 full system tested, Dec 8 demo. The final presentation is on Dec 15 |

Testing covers all 8 required types (unit, functional, system, integration, error handling,
regression, performance, load / stress); files, counts and the load-test results are in
[test_plan.md](test_plan.md). The whole suite runs on every pull request.

## 6. Live features and clinical extensions

| Feature | What it does |
| --- | --- |
| Rep coach | Counts reps, gives a verdict per rep (good / not far enough / form off / cheat) and a coach message naming what to fix; follows the physio's plan (`therapy/plan.py`) |
| Arcade games | Laser dodge (squat) and Lightning mage (arm raise): the character follows the live joint angle, each judged rep replays as an action; other exercises play the Climb game |
| Session summaries | Numbers only, saved on the Pi, shown in the dashboard and sent to the Azure API |
| Clinical insights | Per analysed recording: fatigue drift (slope of range and form distance over the reps; mild at 8 deg, significant at 15 deg), left/right favoring (symmetry index per rep, flagged at 15% on the same side), painful arc (speed in 15 deg bands, flagged when most reps slow to under half the usual speed in the same band). Screening, not diagnosis |
| 3D Ghost Replay | Each rep resampled to 25 frames and replayed as a 3D stick figure (13 joints) over the mean of the reference reps; feet fixed on the floor, scaled by torso length; names the most different joint and where in the rep it differs. Built only from joint coordinates, no video |

## 7. Evaluation results and analysis

The tables and the "Analysis" parts below are copied unchanged from `docs/evaluation.md`. The
Analysis text is the team's own.

## 1. Knee angle methods: 2D vs 3D evaluation

**Date:** 2026-11-27
**Camera:** OAK-D Pro, 1280x800, subpixel stereo depth, IR dots on
**Subject:** 1 person, about 10 slow bodyweight squats per recording, lean calibrated while standing
**Distance:** about 3.5–4 m (limited by the room; no tripod)

### Methods compared

| Method | How the knee angle is computed |
| --- | --- |
| 2D | MediaPipe keypoints in the flat image |
| 3D depth | 2D keypoints + OAK-D depth sampled at each joint, deprojected with camera intrinsics |
| 3D depth sm. | 3D depth with a 5-frame rolling median |
| MP world 3D | MediaPipe's learned 3D pose estimate (world landmarks) |

### Results: facing the camera (377 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 14.0 | 44.0 | 42.7 | **7.2** |
| Impossible angles (%) | 4.4 | 13.7 | 13.0 | **0.0** |
| Avg frame-to-frame jump (deg) | 7.47 | 11.42 | 8.66 | **5.89** |
| Deepest knee, 5th percentile (deg) | 34.2 | 6.5 | 7.6 | **56.4** |

### Results: body turned 45 degrees (308 frames)

| Metric | 2D | 3D depth | 3D depth sm. | MP world 3D |
| --- | --- | --- | --- | --- |
| Avg L/R gap in squat (%) | 13.0 | 41.9 | 39.1 | 16.6 |
| Impossible angles (%) | 11.5 | 13.8 | 11.1 | 9.9 |
| Avg frame-to-frame jump (deg) | 9.93 | 11.34 | 8.97 | 9.28 |
| Deepest knee, 5th percentile (deg) | 29.6 | 14.4 | 16.7 | 26.6 |

### Analysis

Facing the camera, **MP world 3D** was the clear winner across every metric: it had **0.0%** impossible angles, the smallest L/R squat gap (**7.2%** vs 14.0% for 2D and 42.7–44.0% for stereo depth), the smoothest frame-to-frame motion (**5.89°**), and a realistic deepest knee angle (**56.4°**). When the body turned 45°, performance dropped across the board—MP world 3D's L/R gap more than doubled to **16.6%**, impossible angles rose to **9.9%**, and deepest knee angle collapsed to **26.6°**—because turning sideways introduces foreshortening and partial occlusion of the back leg. Raw stereo depth at the keypoints performed much worse than expected (13.0–13.7% impossible angles, >42% L/R gap, and unrealistic 6.5–7.6° deepest angles) because joint keypoints sit near body edges where depth frequently bleeds into the background wall, made worse by the 3.5–4 m camera distance and low-texture clothing.

### Decision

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

### Limitations

- One subject, and about 3.5–4 m distance because of room size and no tripod.
  Repeating at 2–2.5 m with a fixed stand is planned.
- This comparison has no ground truth: "realistic" is judged against typical squat
  ranges. A comparison against a phone level for all four of us followed on
  Dec 10-11 (section 1b).

Raw data: `data/raw/compare_20261127_192059.csv` (front) and
`data/raw/compare_20261127_192352.csv` (45 degrees).

## 1b. Angle check against a phone level (Dec 10-11)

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

### Analysis

Average error (MAE) was **5.7° (3D) / 5.8° (2D)** for the knee and **7.0° (3D) / 8.6° (2D)** for shoulder abduction. While 6–7° is looser than clinical goniometry, it is accurate enough for a home exercise game where targets span wide ranges (for example 45° to 120°) and the goal is tracking rep completion and trends rather than single-degree diagnosis. Notably, 3D substantially reduced the systematic bias on the shoulder (**+1.5°** mean error vs **+6.2°** in 2D). The largest gaps came from a mix of phone-on-skin error (the phone tilts on soft tissue and is only accurate to a few degrees itself), keypoint drift when the arm stays close to the torso at low angles, and differences in body build or clothing. For a physio, the Bland–Altman 95% limits (**-15.7° to +14.1°** for 3D knee; **-16.3° to +19.3°** for 3D shoulder) are critical: they show the worst-case noise on any single reading, meaning a clinician should look at multi-session trends rather than treating a 5–10° shift on one reading as real recovery.

## 2. Coral Edge TPU vs Pi CPU in the live loop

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

**Analysis:**

On the same 1D-CNN squat classifier, the Coral Edge TPU (**0.93–1.05 ms/rep**) was roughly four times slower than the Pi 4 CPU (**0.25 ms/rep** for both float32 and int8), even though all 6 of 6 operations ran on the TPU with 100% agreement. This happens because the model is tiny and runs on a single rep at a time, so USB 2 data transfer and Edge TPU invoke overhead outweigh the compute savings. More importantly, rep judging only happens once per rep—about every 2 seconds—so even the larger contrastive rep encoder running on the Pi CPU (**4.0–6.1 ms/rep**) takes roughly **0.3%** of a rep's duration. The real bottleneck is the camera and MediaPipe pose loop (**6.6 fps** in the classic Climb game and **5.2–5.3 fps** with an arcade game, see section 2b), so adding Coral hardware brings no practical benefit here.

## 2b. Live loop on the Raspberry Pi 4 + OAK-D (Dec 9-11)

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

**Analysis:**

Running at **5.2–5.3 fps** with an arcade game is fast enough for slow, controlled physio exercises: a 2–4 second rep still produces 10–20 frames, which is enough to capture peak angles and keep rep judging fast (**4.4–6.1 ms** per judgement), even though the animation looks slightly choppy. Faster exercises like jumping or rapid kicks would miss peak frames and need roughly **15–30 fps**. Adding the arcade game cost about **1.3–1.4 fps** (down from **6.6 fps** in the classic Climb game) plus an initial sprite-load delay mitigated by disk caching (0.07 s from cache on Mac). While we did not separately measure whether the slight fps drop affects judging accuracy, the game uses the same underlying judging pipeline and makes home rehab noticeably more engaging. For a real patient, Azure's cold-start delay (which timed out at 5 s before we raised the timeout to **20 s**, compared to **~0.5 s** when warm) is low risk: the Pi always saves locally first, so an idle container only causes a brief pause or warning at the end of a session without losing data.

## 3. From a supervised classifier to a contrastive encoder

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

**Analysis:**

Overall, **LSTM** achieved the best aggregate score (**83.5% accuracy, 0.71 macro F1**), ahead of the two-threshold rule (**83.2% / 0.61**) and the 1D-CNN (**80.1% / 0.63**). However, it was **not** best for every person: while LSTM performed strongly on `aradhya` (**94.6% / 0.89**) and `mirza` (**91.3% / 0.77**) and edged out the others on `divyansh` (**67.7% / 0.56**), it collapsed on `aseem` (**37.7% / 0.36**, with 1D-CNN at **42.6% / 0.40**), where the simple two-threshold rule held up much better (**75.4% / 0.43**). Because `aradhya` and `mirza` make up 331 of the 423 samples, neural classifiers trained on only three people easily overfit to their squat mechanics, speed, and body proportions, making `aseem` out-of-distribution. This strongly supports moving away from supervised classifiers toward personalized reference reps, which avoid penalizing different body types and generalize to new exercises without retraining.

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

**Analysis:**

On our four-person recordings, arm raises were easier to rank (**AUC 0.92**, 95% CI 0.86–0.98) than squats (**AUC 0.78**, 95% CI 0.70–0.95) because arm raises are a relatively clean, single-joint movement, whereas squats coordinate multiple joints with more self-occlusion and subtler form errors (simple Euclidean and DTW distances also separated arm raises strongly at 0.98 and 0.95 AUC). The contrast between arm raise's high AUC (**0.92**) and low balanced accuracy (**0.51**) indicates a **threshold mismatch** rather than a poor encoder: the model ranks good and bad reps well, but the single global threshold (**0.508**), fitted only on IntelliRehabDS (Kinect at 30 fps), sits at the wrong cutoff for OAK-D/MediaPipe arm raises—unlike squats, which reached **0.68** balanced accuracy at the same threshold. Comparing against a person's own 3 reference reps means a patient is judged against their own physio-approved safe baseline rather than an idealized standard, making rehab personalized—provided the physio supervises the reference recording and per-exercise thresholds are tuned in future work.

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


## 4. Rep cutter settings and known gaps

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

### Rep counting against a hand count (Dec 10-11)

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

**Analysis:**

After uniform trimming, ReMotion had **6 errors out of 123 hand-counted reps (4.9% total absolute error)**, matching **2 of 6** recordings exactly (`arm_raise_aradhya` 21/21 and `squat_divyansh` 18/18). Every remaining error was a small overcount (**+1** on `squat_aseem` and `arm_raise_mirza`; **+2** on `arm_raise_aseem` and `arm_raise_divyansh`). Unlike the 25 pre-start idle reps in `squat_aseem`, we did not inspect each of these +1/+2 extra reps individually to confirm their exact cause, though plausible sources include transition movements, posture shifts, or brief angle jitter crossing `rep_threshold`. Trimming the start was fair because walking into frame and practicing is not part of the hand-counted workout, and applying the exact same `--head 5` rule to all 6 recordings prevented cherry-picking (with one documented `--last-rep` cut where `Q` was pressed without `0`). Finally, the Pi test on Dec 11 showed that hardware setup is just as critical as the algorithm: mounting the OAK-D above head height tilted down made standing straight read **~150°** (below squat's **160°** `rep_threshold`), preventing any reps from closing until the camera was moved to **hip height pointing straight ahead** (yielding clean **83°, 79°, 82°** reference reps). Likewise, the 25° median outlier rule discarded a valid deep rep (**78°**) when earlier attempts were shallow (**131–154°**), confirming that clear camera-placement and reference-recording checks are essential before home use.

### Observed on the Pi (Dec 11)

- With the OAK-D above head height and tilted down, standing straight read about 150 deg
  at the knee, below the squat `rep_threshold` of 160, so a rep never ended and nothing
  was counted. With the camera at about hip height, pointing straight ahead, reps were
  counted (reference reps 83, 79 and 82 deg).
- Recording a reference: a rep more than 25 deg from the median of the others is thrown
  away. When the first reps were shallow (131-154 deg), the one deep rep (78 deg) was
  the one thrown away.

### Further discussion

[TEAM TO WRITE — NO AI]

## 8. Challenges, solutions and future work

Engineering problems we hit and how they were solved:

| Problem | Solution |
| --- | --- |
| Camera above head height: standing read about 150 deg, no squat rep closed | Camera at hip height, pointing straight ahead |
| A deep reference rep was thrown out by the 25 deg outlier rule after shallow attempts | Re-recorded the reference with the camera fixed (83, 79, 82 deg) |
| Stereo depth at keypoints gave 13.7% impossible knee angles | MediaPipe world 3D, depth off by default |
| Coral gave different answers with BatchNorm after ReLU | BatchNorm before ReLU: 6 of 6 ops on the TPU, 100% same answers |
| 25 idle "reps" before the first real squat in one recording | `model/trim_session.py --head 5`, applied to all six recordings |
| Azure cold start timed out the Pi upload at 5 s | Timeout raised to 20 s; the Pi always saves locally first |
| NaN values in the Clinical insights JSON broke 3 API tests | Every value made JSON-safe, with a guard in the API |
| First Ghost Replay pinned the hips (a squat looked like shrinking legs) | Feet fixed on the floor; camera framed on the chosen rep |
| Code review of the arcade games found a crash risk on clock jumps and shared sprites being changed | Fixed with 6 new tests (PR #22) |

Reflection on the challenges: [TEAM TO WRITE]

Future work:

- **Per-exercise threshold calibration:** one global threshold ranks arm raises well but sits
  at the wrong cutoff; a threshold per exercise (or per patient, from the physio's reference
  session) is the next step.
- **Universal Exercise Engine:** add a new exercise from a physio's reference recording and an
  angle definition only, without new code or training.
- Clinician-labelled data and a goniometer check instead of acted labels and a phone level.
- [TEAM TO WRITE]

## 9. Team contributions

Roles as planned in the proposal (vision and depth pipeline, dataset and LSTM model, game,
cloud dashboard and testing); all four of us recorded data.

| Member | Role | Contributions |
| --- | --- | --- |
| Divyansh Janu | Dataset + LSTM model (with Aseem), game (with Mustafa), cloud dashboard + testing | Repository and pull requests, Raspberry Pi / OAK-D setup and runs, Azure deployment, tests and CI, squat, arm raise and angle-check recordings |
| Mirza Mustafa Ali Khana | Game (with Divyansh) | Code review of the arcade games (PR #22: changes requested, re-review, approval), squat (Nov 28), arm raise and angle-check recordings (Dec 11) |
| Aseem Syed | Vision + depth pipeline (with Aradhya), dataset + LSTM model (with Divyansh) | Squat, arm raise and angle-check recordings (Dec 10) |
| Aradhya Marya | Vision + depth pipeline (with Aseem) | Squat (Nov 28, 2 sessions), arm raise and angle-check recordings (Dec 10), physio reference recordings and game tests on the Pi (Dec 11) |

[TEAM TO FILL: anything else each person did]

## 10. AI assistance reflection

See [ai_reflection.md](ai_reflection.md) (tools, stages, all prompts in
[ai_prompts.md](ai_prompts.md), impact, what was helpful and limiting).
