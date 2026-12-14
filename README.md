# ReMotion

Body-controlled physiotherapy exercises at home. A physiotherapist records three good reps of
an exercise with the patient once; at home a Raspberry Pi 4 with an OAK-D Pro camera judges
every rep against those reference reps, turns good reps into progress in a game, and saves
numbers (never video) for the physio. A cloud API and web app on Azure analyse recordings and
keep each patient's progress.

Durham College, COSC 41001 (Advanced Neural Networks: Deep Learning for Spatial Analysis) and
INFT 41000 (Deploying AI Systems), combined final project.

## Team

Roles as planned in the proposal (vision and depth pipeline, dataset and LSTM model, game,
cloud dashboard and testing); all four of us recorded data.

| Member | Role | Contributions |
| --- | --- | --- |
| Divyansh Janu | Dataset + LSTM model (with Aseem), game (with Mustafa), cloud dashboard + testing | Repository and pull requests, Raspberry Pi / OAK-D setup and runs, Azure deployment, tests and CI, squat, arm raise and angle-check recordings |
| Mirza Mustafa Ali Khana | Game (with Divyansh) | Code review of the arcade games (PR #22: changes requested, re-review, approval), squat (Nov 28), arm raise and angle-check recordings (Dec 11) |
| Aseem Syed | Vision + depth pipeline (with Aradhya), dataset + LSTM model (with Divyansh) | Squat, arm raise and angle-check recordings (Dec 10) |
| Aradhya Marya | Vision + depth pipeline (with Aseem) | Squat (Nov 28, 2 sessions), arm raise and angle-check recordings (Dec 10), physio reference recordings and game tests on the Pi (Dec 11) |

[TEAM TO FILL: anything else each person did]

## Computer vision task

**Pose tracking + temporal rep-quality classification.** MediaPipe Pose tracks 33 body points
in 3D on every camera frame; the rep cutter turns the stream into reps; each rep (30 frames x
102 features) is judged against the physio's reference reps by a contrastive 1D-CNN encoder
(distance between 64-number embeddings) plus rule checks for cheating and range.

| In scope | Out of scope |
| --- | --- |
| Squat, sit to stand, side leg raise, arm raise to the side (`therapy/exercises.py`); our recordings and tests cover squat and arm raise | Diagnosis or any clinical decision |
| One person in front of one OAK-D Pro, front view | Several people in view; side or back views |
| Rep counting, a verdict per rep (good / not far enough / form off / cheat), a coach message | Recording or storing video |
| A physio reference recorded once per patient and exercise | A clinician-validated threshold per exercise or patient |
| Games, session summaries, cloud API and web app, screening views (Clinical insights, 3D Ghost Replay) | Pose estimation on the OAK-D's own chip (MediaPipe runs on the Pi CPU) |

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

### How a rep is judged

1. **Camera:** OAK-D Pro colour stream (`vision/camera.py`). Stereo depth is off by default;
   `--depth-check` turns it on for a distance hint only.
2. **Pose:** MediaPipe Pose, pretrained and frozen, on the host CPU: 33 body points in 3D
   (world landmarks) (`vision/body.py`).
3. **Features:** knee angles, calibrated trunk lean, and the 33 points centred on the hips and
   scaled by shoulder width: 102 numbers per frame (`model/dataset.py`).
4. **Rep cutting:** the exercise's own angle (knee, shoulder or hip) passing a threshold starts
   a rep; implausible reps are ignored; each rep is resampled to 30 frames
   (`model/reference.py:RepSegmenter`, `vision/exercise_angles.py`).
5. **Checks, in order** (`model/coach.py:ReferenceCoach`):
   - cheat: forward trunk lean or shoulder twist beyond what the reference showed
     (`model/reference.py:CheatCheck`);
   - form: the contrastive 1D-CNN encoder (TFLite on the Pi) turns the rep into 64 numbers;
     farther than 0.5075 from the nearest reference rep = form off, and the body part that
     differs most is named (`model/embedding.py`, `model/reference.py:RepJudge`);
   - range: did the rep's best angle reach this level's target (`game/levels.py`).
6. **Game and report:** squats play **Laser dodge**, arm raises **Lightning mage**
   (`game/arcade/`); other exercises play the Climb game (`game/game.py`). A numbers-only
   summary goes to `data/sessions/`, the Flask dashboard (`cloud/dashboard/app.py`) and, with
   an API key, the Azure API.

Squats without a reference fall back to a supervised 1D-CNN classifier trained on our own
recordings (`model/predict.py`).

## Features

| Feature | What it does | Where |
| --- | --- | --- |
| Rep cutter | Cuts the live angle stream into reps and ignores implausible ones; trim tool for recordings | `model/reference.py`, `model/trim_session.py` |
| Contrastive judging | A rep against the physio's own reference reps, per patient and exercise | `model/embedding.py`, `model/reference.py`, `experiments/record_reference.py` |
| Arcade games | Laser dodge (squat), Lightning mage (arm raise): the character follows the live joint angle, and each judged rep replays as an action | `game/arcade/` |
| Clinical insights | Screening flags per recording: fatigue drift (range or form getting worse over the reps), left/right favoring, painful arc (slowing in the same angle band). Not a diagnosis | `therapy/clinical_insights.py` |
| 3D Ghost Replay | Each rep replayed as a 3D stick figure over the reference "ghost", from joint coordinates only (no video); names the joint that differs most | `therapy/ghost_replay.py` |
| Web app | Check a recording (verdicts, Clinical insights, Ghost Replay), Patient progress | `app/streamlit_app.py` |

## Optimizations

| What | Why | Details |
| --- | --- | --- |
| TFLite float32 / int8 on the Pi | Squat classifier 0.25 ms and rep encoder 4.0 - 6.1 ms per rep on the Pi CPU | `model/export_tflite.py`, [docs/evaluation.md](docs/evaluation.md) section 2 |
| Coral Edge TPU compile | 1D-CNN layout changed (BatchNorm before ReLU) so 6 of 6 ops run on the TPU with 100% same answers; 0.93 - 1.05 ms vs 0.25 ms on the CPU, because USB 2 transfer and invoke overhead dominate for one small rep at a time, so the live loop stays on the CPU | [docs/coral.md](docs/coral.md) |
| Depth off in the live loop | MediaPipe world 3D beat stereo depth at keypoints (0% vs 13.7% impossible angles); depth stays an optional distance hint | [docs/evaluation.md](docs/evaluation.md) section 1 |
| Sprite cache | Game sprites drawn once with Pillow and saved as PNG; later runs load them | `game/arcade/art.py` |
| Headless Pi mode | No screen on the Pi; the preview is streamed to a browser | `vision/preview.py` |

## Results (4 people, Dec 10-11)

| What | Result | Details |
| --- | --- | --- |
| Form check, IntelliRehabDS people not seen in training | AUC 0.84 (DTW 0.76) | [docs/evaluation.md](docs/evaluation.md) section 3 |
| Form check on our recordings | arm raise AUC 0.92 (balanced accuracy 0.51 at the global threshold), squat AUC 0.78 (0.68) | section 3 |
| Squat classes on a new person (leave one person out) | LSTM 83.5% / 0.71, rule 83.2% / 0.61, 1D-CNN 80.1% / 0.63 (accuracy / macro F1) | section 3 |
| Knee angle method | MediaPipe world 3D: 0% impossible angles vs 13.7% with stereo depth at keypoints | section 1 |
| Angles against a phone level | MAE knee 5.7 deg (3D) / 5.8 (2D), shoulder 7.0 (3D) / 8.6 (2D) | section 1b |
| Rep counting against a hand count | 6 errors in 123 reps (4.9%), 2 of 6 recordings exact | section 4 |
| Pi 4 + OAK-D live loop | 6.6 fps (Climb), 5.2 - 5.3 fps (arcade games); 4.4 - 6.1 ms to judge a rep | section 2b |

The analysis of these results is the team's own text in [docs/evaluation.md](docs/evaluation.md).

## Setup and running

All commands run from the `ReMotion` folder. `[MAC]` = the MacBook, `[PI]` = the Raspberry Pi.

### 1. Mac: environment and tests

```bash
conda create -n remotion python=3.11 -y && conda activate remotion       # [MAC]
pip install -r requirements-test.txt                                     # [MAC]
python -m pytest -q                                                      # [MAC] all tests
```

### 2. Raspberry Pi 4 + OAK-D Pro + Coral

```bash
# OAK-D USB permission (once); plug the camera into a blue USB 3 port              # [PI]
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger                        # [PI]
conda activate remotion          # [PI] env with depthai, mediapipe, ai-edge-litert, pygame, pillow, opencv

# Copy the code from the Mac (the Pi folder is not a git clone)                    # [MAC]
rsync -av --exclude .git --exclude data --exclude mlruns ./ <pi-user>@remotion.local:~/ReMotion/
```

Camera placement: **hip height, pointing straight ahead**, the whole body in view and the feet
not at the edge of the image. With the camera above the head and tilted down, standing reads
about 150 deg (below the squat's 160 deg rep threshold) and no rep closes.

The Coral is used only by the benchmark; driver and compiler setup in [docs/coral.md](docs/coral.md).

```bash
python -m experiments.coral_benchmark --runs 200                                   # [PI] Coral vs CPU
```

### 3. Physio reference, then play

```bash
python -m therapy.plan new ravi --injured-side left --add squat:2x10:120-90                 # [PI]
python -m experiments.record_reference --patient ravi --exercise squat --headless           # [PI] physio, once
python -m experiments.play --headless --plan ravi                                           # [PI] patient; Enter to start
python -m experiments.play --patient ravi --exercise arm_raise                              # [MAC] with a screen
```

Open `http://remotion.local:8080` on a laptop or phone for the headless preview. Add
`--camera webcam` for a laptop camera. To send session summaries to Azure, set
`REMOTION_API` and `REMOTION_API_KEY` before `play` ([docs/cloud.md](docs/cloud.md)).

### 4. Recording, training, evaluation

```bash
python -m experiments.record_session squat --person aseem     # [MAC] labelled recording
python -m model.trim_session data/raw/<file>.csv --head 5      # [MAC] cut setup time before the first rep
python -m model.train_1dcnn && python -m model.export_tflite   # [MAC]
python -m model.evaluate                                       # [MAC] leave-one-person-out baselines
python -m model.template_eval                                  # [MAC] rep encoder + reference evaluation
python -m experiments.clinical_check                           # [MAC] Clinical insights on data/raw
python -m experiments.ghost_check                              # [MAC] Ghost Replay on data/raw
mlflow ui --backend-store-uri sqlite:///mlflow.db              # [MAC] experiment tracking
```

IntelliRehabDS goes in `data/public/intellirehab/SkeletonData/` (not in git).

### 5. API and web app, local or Docker

```bash
uvicorn service.api:app --port 8000          # [MAC] API, docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py           # [MAC] web app at http://localhost:8501 (needs the API)
docker compose up --build                    # [MAC] both in containers: API 8000, app 8501
```

API endpoints: `GET /health`, `GET /exercises`, `POST /judge` (one rep vs reference reps),
`POST /analyze` (a recorded session CSV: a verdict per rep, plus `clinical_insights` and
`ghost_replay`), `GET /patients`, `GET /sessions/{patient}`, `POST /sessions` (API key),
`GET|POST /references/{patient}/{exercise}`.

### 6. Azure deployment

A merge to `main` runs `.github/workflows/deploy.yml`: Docker build, a container smoke test
(`/health`), then a push to Azure Container Registry tagged with the commit (the tests run in
`ci.yml` on the pull request). Then, in the `azure` conda environment:

```bash
SHA=$(git rev-parse origin/main) && IMG=remotiondj2026.azurecr.io/remotion-api:$SHA     # [MAC]
az containerapp update -n remotion-api -g remotion-rg --image $IMG -o none              # [MAC]
az containerapp update -n remotion-app -g remotion-rg --image $IMG -o none              # [MAC]
```

Web app: https://remotion-app.ambitiousflower-47adba64.canadacentral.azurecontainerapps.io
(scales to zero: the first visit takes about 30 s). The cloud training run and keep-awake
commands are in [docs/cloud.md](docs/cloud.md).

## MLOps and workflow

| Part | How | Where |
| --- | --- | --- |
| Git and pull requests | Every change on a branch, merged by pull request after CI; teammate code review (for example PR #22: changes requested, fixed with tests, approved) | GitHub |
| CI | All tests, then Docker build + container smoke test, on every push and pull request | `.github/workflows/ci.yml` |
| CD | Images pushed to Azure Container Registry from `main`; apps updated to the commit tag | `.github/workflows/deploy.yml` |
| Experiment tracking | Every training / evaluation script logs an MLflow run | `model/tracking.py` |
| Docker | API + web app image; a separate training image | `Dockerfile`, `Dockerfile.train`, `docker-compose.yml` |
| Tests | 8 test types | [docs/test_plan.md](docs/test_plan.md) |
| Final report | Every section of the project | [docs/final_report.md](docs/final_report.md) |
| AI use | Tools, stages, prompts and impact | [docs/ai_reflection.md](docs/ai_reflection.md) |

## Limits (honest list)

- 4 people in our own recordings; all labels are acted by healthy teammates, not judged by a
  clinician.
- Angles were checked against a phone level, not a clinical goniometer; single readings can be
  off by about 15 deg (95% limits in [docs/evaluation.md](docs/evaluation.md) 1b).
- One global distance threshold (0.5075) for every exercise and patient, fitted on
  IntelliRehabDS. On our arm raises it ranks reps well (AUC 0.92) but sits at the wrong cutoff
  (balanced accuracy 0.51). Without a saved physio reference a recording is judged against its
  own first 3 correct reps, which is lenient.
- Cheat limits (20 deg lean, 25 deg twist, +15 deg over the reference) are set by hand.
- A forward lean with almost no knee bend is ignored by the rep cutter instead of being
  flagged as a cheat ([docs/evaluation.md](docs/evaluation.md), section 4).
- The Clinical insights and Ghost Replay limits (8 / 15 deg drift, 15% L/R gap, 0.25 torso
  lengths) are set by hand and not validated with patients.
- The Coral USB TPU is benchmarked but not used in the live loop.

## Data and credits

- IntelliRehabDS: Miron et al., 2021, *Data* 6(5):46, CC BY 4.0,
  https://doi.org/10.5281/zenodo.4610859
- MediaPipe Pose (Google), DepthAI (Luxonis), LiteRT / Edge TPU runtime (Google).
