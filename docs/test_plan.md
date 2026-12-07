# Test plan

All tests are automated with pytest and run on every push and pull request in GitHub
Actions (`.github/workflows/ci.yml`), followed by a Docker build and a container smoke
test. Run them locally from the ReMotion folder:

```bash
python -m pytest -q                         # everything
python -m pytest -q tests/test_api.py       # one area
REMOTION_LOAD_CLIENTS=50 REMOTION_LOAD_REQUESTS=20 python -m pytest tests/test_load.py -s   # heavier load
```

## What is tested, by type

| Type | What it checks | Files |
| --- | --- | --- |
| Unit | Angles, symmetry index, 3D pose maths, smoothing, features, augmentation, rep cutting, cheat rules, levels, plans, metrics, tracking helpers | `test_angles.py`, `test_pose3d.py`, `test_smoothing.py`, `test_dataset.py`, `test_augment.py`, `test_reference.py`, `test_live_fixes.py`, `test_game.py`, `test_plan.py`, `test_evaluate.py`, `test_template_eval.py`, `test_tracking.py` |
| Functional | Each API endpoint does its job: health, exercise list, judge a rep (correct / cheat / not far enough), analyse a whole recording, save and load a physio reference, list sessions | `test_api.py` |
| Integration | Pieces working together: recorder -> CSV -> rep cutter -> judge; Keras model -> TFLite file -> same answers; Kinect data -> MediaPipe features; session log -> dashboard; coach -> game | `test_session_reps.py`, `test_tflite.py`, `test_intellirehab.py`, `test_symmetry_dashboard.py`, `test_cloud.py`, `test_reference.py` |
| System | The Streamlit app talking over real HTTP to the running API, end to end | `test_system.py` |
| Error handling | Unknown exercise, wrong rep shape, text instead of numbers, NaN, empty or non-ReMotion file, too few reference reps, missing reference (404), missing model (503), API down (clear message in the app), no TensorFlow on the Pi (friendly message, no crash) | `test_api.py`, `test_system.py`, `test_live_fixes.py` |
| Regression | Behaviour that once broke stays fixed: Coral layout (BatchNorm before ReLU, one scale per tensor), outlier clipping, case-insensitive patient names, depth off by default, symmetry on the right joint, squat lean the physio accepted is not a cheat | `test_tflite.py`, `test_dataset.py`, `test_cloud.py`, `test_live_fixes.py`, `test_symmetry_dashboard.py` |
| Performance | Time per request is measured and printed (p50 / p95); the live game prints fps and ms per rep on the Pi | `test_load.py`, `experiments/play.py --headless`, `experiments/coral_benchmark.py` |
| Load / stress | Many clients sending requests at the same time: every request must succeed, p95 latency must stay under 2 s; bad requests in a burst must not break the server | `test_load.py` |

## Not covered by automated tests

- The OAK-D camera, MediaPipe on live video and the Raspberry Pi itself: checked by
  hand on the device (`python -m experiments.play --headless`, browser preview).
- Model quality: measured by the evaluation scripts (`model/evaluate.py`,
  `model/template_eval.py`), not by pass/fail tests.
