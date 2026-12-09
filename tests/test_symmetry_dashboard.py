import json

import numpy as np
import pytest

from cloud.dashboard.app import create_app, exercise_groups, side_gap, with_labels
from cloud.session import SessionLog
from vision.angles import symmetry_index


def test_symmetry_index_formula_and_none():
    assert symmetry_index(90, 100) == pytest.approx(10.0)
    assert symmetry_index(None, 100) is None and symmetry_index(0, 0) == 0.0


def test_arm_raise_symmetry_uses_shoulders_not_knees():
    log = SessionLog("arm_raise", "ana")
    # both arms raised together: shoulder angles 90 and 81 -> 10%; knees are ignored
    log.add_rep("correct", .9, 175, 120, best=90, best_left=90, best_right=81)
    s = log.summary()
    assert s["avg_symmetry_gap"] == pytest.approx(10.0) and s["symmetry_joint"] == "shoulder"
    assert s["best_label"] == "Highest arm raise" and s["angle"] == "shoulder abduction"


def test_one_arm_raise_has_no_in_rep_symmetry():
    log = SessionLog("arm_raise", "ana", side="left")
    log.add_rep("correct", .9, 178, 178, best=92, best_left=92, best_right=6)   # right arm at rest
    s = log.summary()
    assert s["avg_symmetry_gap"] is None and s["symmetry_reps"] == 0 and s["side"] == "left"


def test_squat_symmetry_still_on_knees_and_old_reps_work():
    log = SessionLog("squat", "ana")
    log.add_rep("correct", .9, 90, 100, best=90, best_left=90, best_right=100)
    old = SessionLog("squat", "ana")
    old.add_rep("correct", .9, 90, 100)                    # older call style: knees only
    assert log.summary()["avg_symmetry_gap"] == pytest.approx(10.0)
    assert old.summary()["avg_symmetry_gap"] == pytest.approx(10.0)
    assert log.summary()["best_label"] == "Deepest knee bend"


def test_side_gap_between_left_and_right_sessions():
    sessions = [{"side": "left", "best_depth": 80.0}, {"side": "right", "best_depth": 100.0},
                {"side": "left", "best_depth": 90.0}]
    assert side_gap(sessions) == {"left": 90.0, "right": 100.0, "gap": 10.0}
    assert side_gap([{"side": "left", "best_depth": 80.0}]) is None


def test_old_session_gets_labels_from_library():
    s = with_labels({"exercise": "side_leg_raise", "best_depth": 30})
    assert s["best_label"] == "Highest leg raise" and s["short_angle"] == "hip" and s["side"] == "both"


def summary(exercise, side, best, sym=None, date="2026-12-01 10:00"):
    log = SessionLog(exercise, "ana", side=side)
    s = log.summary()
    s.update(date=date, reps_correct=3, reps_total=4, reps_incorrect=1, best_depth=best,
             avg_symmetry_gap=sym, reps=[])
    return s


def test_dashboard_labels_follow_each_exercise(tmp_path):
    for i, s in enumerate([summary("squat", "both", 95.0, 6.0),
                           summary("arm_raise", "left", 88.0, date="2026-12-02 10:00"),
                           summary("arm_raise", "right", 80.0, date="2026-12-03 10:00")]):
        (tmp_path / f"ana_{i}.json").write_text(json.dumps(s))
    client = create_app(tmp_path, tmp_path / "plans").test_client()
    page = client.get("/?patient=ana").get_data(as_text=True)
    assert "Deepest knee bend" in page and "Highest arm raise" in page
    assert "Left vs right knee gap" in page and "Left vs right shoulder gap" in page
    assert "Best knee bend" not in page
    assert "latest left vs right session" in page and "9.1%" in page      # |88-80|/88
    groups = exercise_groups([with_labels(json.loads(p.read_text())) for p in sorted(tmp_path.glob("*.json"))])
    assert [g["key"] for g in groups] == ["squat", "arm_raise"]


def test_coach_reports_both_sides():
    from model.coach import ReferenceCoach
    from model.reference import Reference, RepJudge
    from tests.test_reference import fake_body
    from therapy.exercises import get_exercise

    def encoder(X):
        z = np.ones((len(X), 4))
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    ref = Reference("p", "arm_raise", np.zeros((3, 30, 102), np.float32), [90] * 3)
    coach = ReferenceCoach(get_exercise("arm_raise"), RepJudge(ref, encoder, threshold=.5))
    up, down = fake_body(.47), fake_body(.22)
    result = [r for r in (coach.update(b, 60) for b in [down] * 3 + [up] * 10 + [down] * 2) if r][0]
    assert result.best_left > 80 and result.best_right < 30            # only the left arm moved
