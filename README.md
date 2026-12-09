# ReMotion

Body-controlled physiotherapy exercises at home. A physiotherapist records three good
reps of an exercise with the patient once; at home a Raspberry Pi with an OAK-D Pro
camera judges every rep, turns good reps into progress in a small climbing game, and
saves numbers (never video) for the physio's dashboard.

Durham College, COSC 41001 (Advanced Neural Networks: Deep Learning for Spatial
Analysis), final project. Team: Divyansh Janu, Mirza Mustafa Ali Khana, Aseem Syed,
Aradhya Marya.

## How a rep is judged

1. **Camera:** OAK-D Pro colour stream (`vision/camera.py`). Stereo depth is off by
   default; `--depth-check` turns it on for a distance hint only.
2. **Pose:** MediaPipe Pose, pretrained and frozen, on the host CPU: 33 body points in
   3D (world landmarks) (`vision/body.py`).
3. **Features:** knee angles, calibrated trunk lean, and the 33 points centred on the
   hips and scaled by shoulder width: 102 numbers per frame (`model/dataset.py`).
4. **Rep cutting:** the exercise's own angle (knee, shoulder or hip) passing a
   threshold starts a rep; implausible reps are ignored; each rep is resampled to 30
   frames (`model/reference.py:RepSegmenter`, `vision/exercise_angles.py`).
5. **Checks, in order** (`model/coach.py:ReferenceCoach`):
   - cheat: forward trunk lean or shoulder twist beyond what the reference showed
     (`model/reference.py:CheatCheck`);
   - form: a contrastive 1D-CNN encoder (TFLite on the Pi) turns the rep into 64
     numbers; too far from the physio's reference reps = form off, and the body part
     that differs most is named (`model/embedding.py`, `model/reference.py:RepJudge`);
   - range: did the rep's best angle reach this level's target (`game/levels.py`).
6. **Game and report:** the Climb game follows the physio's plan (`experiments/play.py`,
   `therapy/plan.py`); a numbers-only summary per exercise goes to `data/sessions/`
   and the Flask dashboard (`cloud/session.py`, `cloud/dashboard/app.py`).

Squats without a reference fall back to a supervised 1D-CNN classifier trained on our
own recordings (`model/predict.py`, Keras on the Mac, TFLite on the Pi).

## Hardware: what runs where

| Part | Used for | Not used for |
| --- | --- | --- |
| OAK-D Pro | colour camera; optional stereo depth for the distance check | pose on the Myriad X VPU, IR flood light / dark-room mode (not implemented) |
| Raspberry Pi 4 (8 GB) | the home device: MediaPipe pose, rep encoder (TFLite, CPU), game, headless mode with a browser preview at `http://remotion.local:8080` | |
| Coral USB TPU | benchmark of the 1D-CNN classifier on the Edge TPU (`experiments/coral_benchmark.py`) | the live game: the Pi CPU is faster for these small models |
| MacBook Air M3 | training, evaluation, recording, dashboard | |

## Results so far

| What | Result | Details |
| --- | --- | --- |
| Form check, IntelliRehabDS people not seen in training | AUC 0.84 (DTW 0.76), same on the Azure run | [docs/template_eval.md](docs/template_eval.md) |
| Same, exercise also not seen in training | AUC 0.78 / 0.77 Azure run (DTW 0.67), only 100 test reps | same |
| Our squats (new exercise, people and camera) | AUC 0.86 / 0.89 Azure run (DTW 0.83), 2 people | same |
| Squat classes on a new person (2 people) | rule 0.77, 1D-CNN 0.65, LSTM 0.65 macro F1 | [docs/person_eval.md](docs/person_eval.md) |
| Knee angle method | MediaPipe world 3D: 0% impossible angles vs 13.7% with stereo depth at keypoints | [docs/evaluation.md](docs/evaluation.md) |
| Speed on the Pi | 5.5 - 6.8 fps live; about 6 ms to judge a rep | [docs/evaluation.md](docs/evaluation.md) |
| Coral Edge TPU | 1D-CNN fully on the TPU, 100% same answers, 0.93 - 1.05 ms (CPU 0.25 ms) | [docs/coral.md](docs/coral.md) |

The measurements behind the main design choices (MediaPipe 3D instead of depth fusion, Pi CPU
instead of the Coral in the live loop, contrastive encoder instead of a classifier) are
in [docs/evaluation.md](docs/evaluation.md).

## Running it

From the ReMotion folder, in the `remotion` conda environment:

```bash
python -m pytest -q                                                    # tests
python -m therapy.plan new ravi --injured-side left --add squat:2x10:120-90
python -m experiments.record_reference --patient ravi --exercise squat          # physio, once
python -m experiments.play --plan ravi                                          # patient
python -m experiments.play --patient ravi --exercise arm_raise --depth-check    # with distance hint
python -m experiments.play --headless --patient ravi --exercise arm_raise       # Pi, no screen
python -m cloud.dashboard.app                                                   # http://127.0.0.1:5000
```

Add `--camera webcam` to use a laptop camera instead of the OAK-D. On the Pi without a
screen, add `--headless` and type Enter in the terminal to start.

Training and evaluation (Mac):

```bash
python -m experiments.record_session squat --person aseem   # labelled recordings
python -m model.train_1dcnn && python -m model.export_tflite
python -m model.evaluate                                     # leave-one-person-out baselines
python -m model.pretrain                                     # classifier pretraining on IntelliRehabDS
python -m model.template_eval                                # rep encoder + reference evaluation
```

IntelliRehabDS goes in `data/public/intellirehab/SkeletonData/` (not in git).

## Web app, API, Docker, tracking

| Part | How to run | Where |
| --- | --- | --- |
| REST API (FastAPI) | `uvicorn service.api:app --port 8000`, docs at http://localhost:8000/docs | `service/api.py`, `service/core.py` |
| Streamlit app | `streamlit run app/streamlit_app.py` (needs the API; `REMOTION_API` sets its address) | `app/streamlit_app.py` |
| Docker | `docker compose up --build`: API on port 8000, app on port 8501 | `Dockerfile`, `docker-compose.yml`, `requirements-serve.txt` |
| Experiment tracking | every training / evaluation script logs an MLflow run; `mlflow ui --backend-store-uri sqlite:///mlflow.db` | `model/tracking.py` |
| CI | GitHub Actions: all tests, then Docker build + container smoke test | `.github/workflows/ci.yml`, `requirements-test.txt` |
| Test plan | test types and where each is covered | [docs/test_plan.md](docs/test_plan.md) |
| Cloud (Azure) | API + Streamlit on Azure Container Apps, images in Azure Container Registry, training run on Azure Container Instances with data in Blob Storage | [docs/cloud.md](docs/cloud.md), `.github/workflows/deploy.yml`, `Dockerfile.train`, `cloud/train_job.py` |

API endpoints: `GET /health`, `GET /exercises`, `POST /judge` (one rep vs reference reps),
`POST /analyze` (a recorded session CSV, one verdict per rep), `GET /patients`,
`GET /sessions/{patient}`, `GET|POST /references/{patient}/{exercise}`.

## Limits (honest list)

- Only 2 people in our own recordings so far; all our labels are acted by healthy
  teammates, not judged by a clinician.
- No goniometer check yet: angle accuracy in degrees has not been measured.
- One global distance threshold for every exercise and patient, fitted on
  IntelliRehabDS and not validated on held-out people.
- Cheat limits (20 deg lean, 25 deg twist, +15 deg over the reference) are set by
  hand; checked on one recording only (9 cheat reps: 7 cheat, 1 form, 1 ignored).
- A forward lean with almost no knee bend is ignored by the rep cutter instead of being
  flagged as a cheat ([docs/evaluation.md](docs/evaluation.md), section 4).
- Symmetry within a session only exists when both sides move together; for one-sided
  exercises the dashboard compares the latest left and right sessions.
- Firebase upload exists (`cloud/upload.py`) but is optional; summaries are stored
  locally.

## Data and credits

- IntelliRehabDS: Miron et al., 2021, *Data* 6(5):46, CC BY 4.0,
  https://doi.org/10.5281/zenodo.4610859
- MediaPipe Pose (Google), DepthAI (Luxonis), LiteRT / Edge TPU runtime (Google).
