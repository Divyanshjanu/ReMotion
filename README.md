# ReMotion

**Physiotherapy exercises at home, judged in real time and turned into a game.**

[![CI](https://github.com/Divyanshjanu/ReMotion/actions/workflows/ci.yml/badge.svg)](https://github.com/Divyanshjanu/ReMotion/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-297%20passing-brightgreen)
![License](https://img.shields.io/badge/license-proprietary-lightgrey)

A physiotherapist records three good reps of an exercise with the patient once. At home, a
Raspberry Pi 4 with an OAK-D Pro camera tracks the patient's body in 3D, judges **every rep
against the physio's own reference reps**, turns good reps into progress in an arcade game, and
saves numbers only (never video) for the physio to review.

Built by a team of four as a final project at Durham College (COSC 41001).

---

## Highlights

- **Reference-based judging:** a contrastive 1D-CNN encoder compares each rep with the physio's
  reference reps for that patient and exercise, instead of one fixed "correct" form.
- **Runs on the edge:** pose tracking and judging run live on a Raspberry Pi 4 (TFLite, 4.0 -
  6.1 ms to judge a rep).
- **Cheat detection:** trunk lean and shoulder twist beyond what the reference showed are flagged.
- **Arcade games:** *Laser Dodge* for squats and *Lightning Mage* for arm raises; the character
  follows the live joint angle.
- **Privacy first:** only joint coordinates and numbers are stored; no video is recorded.
- **Screening views for the physio:** Clinical Insights (fatigue drift, left/right favoring,
  painful arc) and a 3D Ghost Replay of each rep over the reference.
- **Full MLOps:** FastAPI + Streamlit, Docker, GitHub Actions CI/CD, MLflow tracking, 8 test types.

---

## Architecture

```
 OAK-D Pro (colour) --USB--> Raspberry Pi 4                         session summary
                             MediaPipe Pose (33 points, 3D)         (numbers only)
                             rep cutter -> cheat check ->           POST /sessions
                             encoder (TFLite) -> range check  ----------------------+
                             -> coach -> game                                       |
                             browser preview :8080                                  v
 Coral USB TPU: benchmark only                        Azure Container Apps: FastAPI API + Streamlit app
                                                      Azure Blob Storage: sessions, recordings
 MacBook Air M3: recording, training,                 Azure Container Registry: images
 evaluation, MLflow                                   Azure Container Instances: training run
 GitHub: branch -> pull request -> CI (tests, Docker) -> review -> merge -> image pushed to the registry
```

> The Azure deployment ran during the project and has since been shut down. Everything else
> runs locally or in Docker (see [Getting started](#getting-started)).

### How a rep is judged

1. **Camera:** OAK-D Pro colour stream (`vision/camera.py`). Stereo depth is off by default;
   `--depth-check` turns it on as a distance hint only.
2. **Pose:** MediaPipe Pose (pretrained, frozen) on the Pi CPU gives 33 body points in 3D
   (`vision/body.py`).
3. **Features:** 102 numbers per frame: the 33 points centred on the hips and scaled by shoulder
   width, plus knee angles and calibrated trunk lean (`model/dataset.py`).
4. **Rep cutting:** the exercise's own angle (knee, shoulder or hip) passing a threshold starts a
   rep; implausible reps are ignored; each rep is resampled to 30 frames
   (`model/reference.py:RepSegmenter`, `vision/exercise_angles.py`).
5. **Checks, in order** (`model/coach.py:ReferenceCoach`):
   - **Cheat:** forward trunk lean or shoulder twist beyond the reference
     (`model/reference.py:CheatCheck`).
   - **Form:** the encoder turns the rep into a 64-number embedding; farther than 0.5075 from the
     nearest reference rep means form is off, and the body part that differs most is named
     (`model/embedding.py`, `model/reference.py:RepJudge`).
   - **Range:** did the rep's best angle reach this level's target (`game/levels.py`).
6. **Game and report:** squats play **Laser Dodge**, arm raises **Lightning Mage**
   (`game/arcade/`), other exercises play the Climb game (`game/game.py`). A numbers-only summary
   goes to `data/sessions/`, the local dashboard (`cloud/dashboard/app.py`) and the API.

Squats without a reference fall back to a supervised 1D-CNN classifier trained on our own
recordings (`model/predict.py`).

### The encoder

```
rep (30 frames x 102 features)
  -> Conv1D(64, k=5) -> BatchNorm -> ReLU -> MaxPool(2)
  -> Conv1D(64, k=3) -> BatchNorm -> ReLU -> GlobalAveragePool
  -> L2 normalise -> 64-number embedding
```

Trained with supervised contrastive loss on IntelliRehabDS (9 exercises, correct and incorrect
reps), then exported to TFLite for the Pi.

---

## Features

| Feature | What it does | Where |
| --- | --- | --- |
| Rep cutter | Cuts the live angle stream into reps and ignores implausible ones; trim tool for recordings | `model/reference.py`, `model/trim_session.py` |
| Contrastive judging | Judges a rep against the physio's own reference reps, per patient and exercise | `model/embedding.py`, `model/reference.py`, `experiments/record_reference.py` |
| Arcade games | Laser Dodge (squat), Lightning Mage (arm raise): the character follows the live joint angle, and each judged rep replays as an action | `game/arcade/` |
| Physio plans | Exercise library and patient plans with sets, reps, rest and angle targets | `therapy/` |
| Clinical Insights | Screening flags per recording: fatigue drift, left/right favoring, painful arc. Not a diagnosis | `therapy/clinical_insights.py` |
| 3D Ghost Replay | Each rep replayed as a 3D stick figure over the reference "ghost", from joint coordinates only; names the joint that differs most | `therapy/ghost_replay.py` |
| Web app | Check a recording (verdicts, Clinical Insights, Ghost Replay) and patient progress | `app/streamlit_app.py` |

**Supported exercises:** squat, sit to stand, side leg raise, arm raise to the side
(`therapy/exercises.py`). Our recordings and tests cover squat and arm raise.

---

## Results

Measured with 4 people (Dec 10-11) and on IntelliRehabDS.

| What | Result |
| --- | --- |
| Form check, IntelliRehabDS people not seen in training | AUC **0.84** (DTW baseline 0.76) |
| Form check on our recordings | Arm raise AUC **0.92**, squat AUC **0.78** |
| Squat classes on a new person (leave one person out) | LSTM 83.5%, rule 83.2%, 1D-CNN 80.1% accuracy |
| Knee angle method | MediaPipe world 3D: **0%** impossible angles vs 13.7% with stereo depth |
| Angles against a phone level | Mean error: knee 5.7 deg, shoulder 7.0 deg |
| Rep counting against a hand count | 6 errors in 123 reps (4.9%) |
| Pi 4 + OAK-D live loop | 5.2 - 6.6 fps; 4.4 - 6.1 ms to judge a rep |

Full numbers and the team's analysis: [docs/evaluation.md](docs/evaluation.md).

### Performance work

| What | Result |
| --- | --- |
| TFLite on the Pi | Squat classifier 0.25 ms, rep encoder 4.0 - 6.1 ms per rep |
| Coral Edge TPU | Model layout changed so 6 of 6 ops run on the TPU with identical answers (0.93 - 1.05 ms). USB transfer overhead makes it slower than the CPU for one small rep, so the live loop stays on the CPU ([docs/coral.md](docs/coral.md)) |
| Depth off in the live loop | MediaPipe world 3D beat stereo depth at keypoints |
| Sprite cache | Game sprites drawn once and cached as PNG for fast start-up |
| Headless Pi | No screen needed; the preview streams to a browser |

---

## Tech stack

| Area | Tools |
| --- | --- |
| Vision | MediaPipe Pose, OpenCV, DepthAI (OAK-D Pro) |
| Model | TensorFlow / Keras, TFLite (LiteRT), Edge TPU compiler |
| Hardware | Raspberry Pi 4, OAK-D Pro, Coral USB TPU |
| Game | Pygame, Pillow |
| Backend and app | FastAPI, Streamlit, Flask |
| Cloud | Azure Container Apps, Blob Storage, Container Registry, Container Instances |
| MLOps | Docker, GitHub Actions, MLflow, pytest |

---

## Getting started

All commands run from the `ReMotion` folder.

### 1. Environment and tests

```bash
conda create -n remotion python=3.11 -y && conda activate remotion
pip install -r requirements-test.txt
python -m pytest -q
```

### 2. Raspberry Pi 4 + OAK-D Pro

```bash
# OAK-D USB permission (once); plug the camera into a blue USB 3 port
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
conda activate remotion   # env with depthai, mediapipe, ai-edge-litert, pygame, pillow, opencv

# Copy the code from your computer to the Pi
rsync -av --exclude .git --exclude data --exclude mlruns ./ <pi-user>@remotion.local:~/ReMotion/
```

**Camera placement:** hip height, pointing straight ahead, whole body in view. A camera above
the head tilted down makes standing read about 150 deg, below the squat's 160 deg threshold, so
no rep closes.

The Coral is used only by the benchmark (`python -m experiments.coral_benchmark --runs 200`);
setup in [docs/coral.md](docs/coral.md).

### 3. Record a physio reference, then play

```bash
python -m therapy.plan new ravi --injured-side left --add squat:2x10:120-90
python -m experiments.record_reference --patient ravi --exercise squat --headless   # physio, once
python -m experiments.play --headless --plan ravi                                   # patient; Enter to start
python -m experiments.play --patient ravi --exercise arm_raise                      # with a screen
```

Open `http://remotion.local:8080` on a laptop or phone for the headless preview. Add
`--camera webcam` to use a laptop camera.

### 4. Recording, training, evaluation

```bash
python -m experiments.record_session squat --person aseem     # labelled recording
python -m model.trim_session data/raw/<file>.csv --head 5      # cut set-up time before the first rep
python -m model.train_1dcnn && python -m model.export_tflite
python -m model.evaluate                                       # leave-one-person-out baselines
python -m model.template_eval                                  # rep encoder + reference evaluation
python -m experiments.clinical_check                           # Clinical Insights on data/raw
python -m experiments.ghost_check                              # Ghost Replay on data/raw
mlflow ui --backend-store-uri sqlite:///mlflow.db              # experiment tracking
```

IntelliRehabDS goes in `data/public/intellirehab/SkeletonData/` (not in git).

### 5. API and web app

```bash
uvicorn service.api:app --port 8000          # API, docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py           # web app at http://localhost:8501 (needs the API)
docker compose up --build                    # both in containers: API 8000, app 8501
```

**API endpoints:** `GET /health`, `GET /exercises`, `POST /judge` (one rep vs reference reps),
`POST /analyze` (a recorded session CSV: a verdict per rep, plus `clinical_insights` and
`ghost_replay`), `GET /patients`, `GET /sessions/{patient}`, `POST /sessions` (API key),
`GET|POST /references/{patient}/{exercise}`.

### 6. Cloud deployment (archived)

During the project, `.github/workflows/deploy.yml` built the Docker image, ran a container smoke
test and pushed it to Azure Container Registry; the API and web app ran on Azure Container Apps,
and the encoder was trained in the cloud with results in Blob Storage. The deployment is now
shut down and the workflow runs only when started by hand. Details: [docs/cloud.md](docs/cloud.md).

---

## MLOps and workflow

| Part | How | Where |
| --- | --- | --- |
| Git and pull requests | Every change on a branch, merged by pull request after CI, with teammate code review | GitHub |
| CI | All tests, then Docker build and container smoke test, on every push and pull request | `.github/workflows/ci.yml` |
| CD | Image built and pushed to Azure Container Registry, tagged with the commit | `.github/workflows/deploy.yml` |
| Experiment tracking | Every training and evaluation script logs an MLflow run | `model/tracking.py` |
| Docker | API + web app image, plus a separate training image | `Dockerfile`, `Dockerfile.train`, `docker-compose.yml` |
| Tests | 297 tests across 8 test types | [docs/test_plan.md](docs/test_plan.md) |

---

## Limitations

- Our own recordings cover 4 people; labels were acted by healthy teammates, not judged by a
  clinician.
- Angles were checked against a phone level, not a clinical goniometer; single readings can be
  off by about 15 deg.
- One global distance threshold (0.5075) is used for every exercise and patient. On our arm
  raises it ranks reps well (AUC 0.92) but sits at the wrong cutoff (balanced accuracy 0.51).
- Cheat limits and the Clinical Insights / Ghost Replay limits are set by hand and not yet
  validated with patients.
- A forward lean with almost no knee bend is ignored by the rep cutter instead of flagged.
- The Coral USB TPU is benchmarked but not used in the live loop.

ReMotion is a research prototype, not a medical device.

---

## Data and credits

- IntelliRehabDS: Miron et al., 2021, *Data* 6(5):46, CC BY 4.0,
  https://doi.org/10.5281/zenodo.4610859
- MediaPipe Pose (Google), DepthAI (Luxonis), LiteRT / Edge TPU runtime (Google).

## License

Copyright (c) 2026 Divyansh Janu. All rights reserved. See [LICENSE](LICENSE).
