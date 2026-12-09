"""Unit tests for four live-pipeline fixes: twist baseline + wrap, left/right session keys,
no judging during countdown/rest, and one deep-squat knee floor."""
from types import SimpleNamespace

import numpy as np
import pytest

from model.reference import CheatCheck, RepSegmenter, rep_twist_change
from tests.test_live_fixes import make_rep
from tests.test_reference import fake_body
from therapy.exercises import get_exercise
from vision.angles import MIN_REAL_KNEE_ANGLE, robust_low
from vision.pose3d import wrap_deg


# ---------- 1. shoulder twist: own baseline, wrapped difference ----------
def test_wrap_deg():
    assert wrap_deg(358) == pytest.approx(-2)
    assert wrap_deg(-358) == pytest.approx(2)
    assert wrap_deg(179 - (-179)) == pytest.approx(-2)
    assert np.allclose(wrap_deg([0, 180, -180, 90]), [0, -180, -180, 90])


def test_standing_turned_to_the_camera_is_not_a_twist():
    check = CheatCheck(np.stack([make_rep(5, twist_deg=0)] * 3))      # clinic: square to the camera
    assert check.check(make_rep(5, twist_deg=40)) == (None, None)       # home: whole rep 40 deg turned
    assert check.check(make_rep(5, twist_deg=-70)) == (None, None)


def test_turning_during_the_rep_is_still_a_twist():
    check = CheatCheck(np.stack([make_rep(5, twist_deg=0)] * 3))
    reason, part = check.check(make_rep(5, twist_deg=np.linspace(40, 80, 30)))   # turned stance + 40 deg turn
    assert part == "shoulders" and "twist" in reason


def test_twist_wraps_around_180():
    jitter = np.where(np.arange(30) % 2 == 0, 179.0, -179.0)           # facing away: 179 / -179 deg
    change = rep_twist_change(make_rep(5, twist_deg=jitter))
    assert np.abs(change).max() == pytest.approx(2, abs=0.1)
    check = CheatCheck(np.stack([make_rep(5, twist_deg=0)] * 3))
    assert check.check(make_rep(5, twist_deg=jitter)) == (None, None)


def test_reference_turning_raises_the_limit():
    turning = make_rep(5, twist_deg=np.linspace(0, 20, 30))         # physio's reps turn 20 deg
    loose = CheatCheck(np.stack([turning] * 3))
    expected = float(np.percentile(np.abs(rep_twist_change(turning)), 90)) + 15
    assert expected > 25 and loose.twist_limit == pytest.approx(expected, abs=0.1)
    assert loose.check(make_rep(5, twist_deg=np.linspace(0, 20, 30))) == (None, None)


def test_body_shoulder_twist_wraps():
    from vision.body import BodyTracker
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=1.0) for _ in range(33)]
    a = np.radians(-179.0)                                              # live twist -179 deg
    for i, p in {11: (np.cos(a) * .2, -.5, np.sin(a) * .2), 12: (-np.cos(a) * .2, -.5, -np.sin(a) * .2),
                 23: (.1, 0, 0), 24: (-.1, 0, 0), 25: (.1, .4, 0), 26: (-.1, .4, 0),
                 27: (.1, .8, 0), 28: (-.1, .8, 0)}.items():
        lms[i] = SimpleNamespace(x=p[0], y=p[1], z=p[2], visibility=1.0)
    res = SimpleNamespace(pose_landmarks=object(), pose_world_landmarks=SimpleNamespace(landmark=lms))
    tracker = BodyTracker.__new__(BodyTracker)
    tracker.pose = SimpleNamespace(process=lambda rgb: res)
    tracker.up, tracker.twist0, tracker.calibrated = (0.0, -1.0, 0.0), 179.0, True
    body = tracker.process(np.zeros((4, 4, 3), np.uint8))
    assert body.shoulder_twist == pytest.approx(2, abs=0.1)            # not 358


# ---------- 2. left and right sessions are kept apart ----------
def test_session_keys_split_left_and_right():
    from experiments.play import effective_side, new_log, session_key
    left = SimpleNamespace(exercise="arm_raise", side="left")
    right = SimpleNamespace(exercise="arm_raise", side="right")
    coach = SimpleNamespace(side=None)
    assert session_key(left, coach) == ("arm_raise", "left")
    assert session_key(right, coach) == ("arm_raise", "right")
    assert session_key(left, coach) != session_key(right, coach)
    both = SimpleNamespace(exercise="arm_raise", side="both")
    assert session_key(both, SimpleNamespace(side="right")) == ("arm_raise", "right")   # reference side
    assert session_key(SimpleNamespace(exercise="squat", side="both"), SimpleNamespace(side=None)) == ("squat", "both")
    assert effective_side(both, SimpleNamespace()) == "both"
    assert new_log(left, coach, "ana").side == "left"
    assert new_log(SimpleNamespace(exercise="squat", side="both"), coach, "ana").side == "both"


# ---------- 3. no judging during countdown or rest ----------
def test_judging_now():
    from experiments.play import judging_now
    assert judging_now(started=True, resting=False, done=False)
    assert not judging_now(started=False, resting=False, done=False)   # countdown
    assert not judging_now(started=True, resting=True, done=False)     # rest between sets
    assert not judging_now(started=True, resting=False, done=True)     # plan finished


class OkJudge:
    def judge(self, rep):
        from model.reference import Verdict
        return Verdict(True, 0.1, 0.5, None)


def test_movement_during_rest_never_ends_as_a_rep():
    from model.coach import ReferenceCoach
    arm = get_exercise("arm_raise")
    up, down = fake_body(.47), fake_body(.22)
    coach = ReferenceCoach(arm, OkJudge())
    for b in [down] * 3 + [up] * 10:            # arm goes up while resting ...
        assert coach.idle(b) is None
    assert coach.angle is not None and coach.angle > 30          # live angle still shown
    results = [coach.update(b, 40) for b in [down] * 3]           # ... rest ends with the arm coming down
    assert not any(results)
    results = [coach.update(b, 40) for b in [up] * 10 + [down] * 2]   # a real rep after the rest
    assert sum(r is not None for r in results) == 1


def test_idle_drops_a_half_finished_rep():
    from model.coach import ReferenceCoach
    arm = get_exercise("arm_raise")
    up, down = fake_body(.47), fake_body(.22)
    coach = ReferenceCoach(arm, OkJudge())
    for b in [down] * 3 + [up] * 6:
        coach.update(b, 40)
    assert coach.segmenter.frames
    coach.idle(up)
    assert coach.segmenter.frames == [] and coach.buffers.left == []


def test_segmenter_reset():
    seg = RepSegmenter(get_exercise("arm_raise"))
    for _ in range(10):
        seg.update(np.zeros(102), 90.0)
    seg.reset()
    assert seg.update(np.zeros(102), 10.0) is None and seg.frames == []


def test_cnn_coach_reset_and_idle():
    from model.coach import CnnCoach

    class FakeClassifier:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    clf = FakeClassifier()
    coach = CnnCoach(get_exercise("squat"), classifier=clf)
    body = SimpleNamespace(knee=120.0)
    assert coach.idle(body) is None and coach.angle == 120.0 and clf.resets == 1


def test_rep_classifier_reset():
    from model.predict import RepClassifier
    clf = RepClassifier(model=object())
    clf.frames = [np.zeros(102)] * 5
    clf.reset()
    assert clf.frames == []


# ---------- 4. one deep-squat knee floor ----------
def test_squat_max_peak_matches_knee_floor():
    squat = get_exercise("squat")
    assert squat.max_peak == MIN_REAL_KNEE_ANGLE == 25.0


def test_very_deep_squat_agrees_everywhere():
    squat = get_exercise("squat")
    knees = [27.0] * 10 + [30.0] * 10
    best_summary = robust_low(knees)              # min_left / min_right in the session summary
    assert best_summary == pytest.approx(27.0)
    assert squat.plausible(27.0)                  # the rep cutter keeps it too
    assert robust_low([20.0, 22.0, 24.0]) is None # below the floor: glitch, dropped by both
    assert not squat.plausible(24.0)
