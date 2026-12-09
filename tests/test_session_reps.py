from types import SimpleNamespace

import numpy as np

from model.recorder import SessionRecorder, exercise_of
from model.session_reps import rep_label, session_reps
from model.dataset import CLASSES

STAND = {0: (0, -.65, 0), 11: (.2, -.5, 0), 12: (-.2, -.5, 0), 13: (.22, -.25, 0), 14: (-.22, -.25, 0),
         15: (.23, 0, 0), 16: (-.23, 0, 0), 23: (.1, 0, 0), 24: (-.1, 0, 0), 25: (.1, .45, 0),
         26: (-.1, .45, 0), 27: (.1, .9, 0), 28: (-.1, .9, 0)}


def landmarks(arm_deg):
    pts = dict(STAND)
    a = np.radians(arm_deg)
    pts[13] = (.2 + .25 * np.sin(a), -.5 + .25 * np.cos(a), 0)      # left elbow around the shoulder
    pts[15] = (.2 + .5 * np.sin(a), -.5 + .5 * np.cos(a), 0)
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    for i, (x, y, z) in pts.items():
        lms[i] = SimpleNamespace(x=x, y=y, z=z, visibility=1.0)
    return lms


def record(tmp_path, person, plan):
    """plan: list of (label key, peak angle or None for standing frames)."""
    rec = SessionRecorder("arm_raise", out_dir=tmp_path, person=person)
    for key, peak in plan:
        rec.set_label(key)
        curve = [5] * 6 if peak is None else list(np.linspace(5, peak, 8)) + list(np.linspace(peak, 5, 8))
        for deg in curve:
            rec.write(landmarks(deg), 178, 178, 2)
    rec.close()
    return rec.path


def test_exercise_of():
    assert exercise_of("data/raw/arm_raise_mirza_20261203_101010.csv") == "arm_raise"
    assert exercise_of("data/raw/sit_to_stand_20261203_101010.csv") == "sit_to_stand"
    assert exercise_of("data/raw/compare_x.csv") is None


def test_rep_label_prefers_non_idle():
    idle, correct = CLASSES.index("idle"), CLASSES.index("correct")
    assert rep_label(np.array([idle] * 5 + [correct] * 3)) == "correct"
    assert rep_label(np.array([idle] * 4)) == "idle"


def test_session_reps_cuts_and_labels(tmp_path):
    path = record(tmp_path, "ana", [("0", None), ("1", 90), ("1", 95), ("0", None), ("2", 50),
                                    ("0", None), ("1", 35), ("0", None)])          # 35 deg = noise
    reps = session_reps(path, "arm_raise", side="left")
    assert [r.label for r in reps] == ["correct", "correct", "incorrect"]
    assert reps[0].sample.shape == (30, 102) and 85 < reps[0].best < 95


def test_our_scores_any_exercise(tmp_path):
    from model.template_eval import our_scores

    def encoder(X):                       # stand-in: embedding = how high the arm went
        z = np.stack([[x[:, 3 + 13 * 3 + 1].min(), 1.0] for x in X])
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    for person in ("ana", "ben"):
        record(tmp_path, person, [("0", None)] + [("1", 90)] * 5 + [("2", 50)] * 2 + [("3", 140)] + [("0", None)])
    out, counts = our_scores(str(tmp_path / "*.csv"), "arm_raise", ["euclid", "supcon"], encoder, 0.05)
    assert counts["ana"] == {"correct": 5, "incorrect": 2, "cheat": 1}
    assert set(out) == {"euclid", "supcon"}
    assert len(out["supcon"]["bad"]) == 2 * 5 and out["supcon"]["bad"].sum() == 6


def test_hand_count_and_count_check(tmp_path):
    from experiments.count_check import check, report
    from experiments.record_session import save_hand_count
    path = record(tmp_path, "ana", [("0", None), ("1", 90), ("1", 92), ("2", 50), ("0", None)])
    counts = tmp_path / "counts.csv"
    save_hand_count(path, "arm_raise", "ana", 4, counts)
    rows = check(counts, raw_dir=tmp_path)
    assert rows[0]["remotion"] == 3 and rows[0]["error"] == -1
    assert "missed" in report(rows) and "| -1 |" in report(rows)


def test_shallow_squat_limit_keeps_half_squats():
    from therapy.exercises import get_exercise
    squat = get_exercise("squat")
    assert squat.plausible(150) and squat.plausible(140)     # half squats are kept (judged by range)
    assert not squat.plausible(158)                           # barely past the 160 deg start: noise
