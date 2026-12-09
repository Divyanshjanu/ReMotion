import sys
from types import SimpleNamespace

import numpy as np
import pytest

from game.game import GameState
from game.levels import LevelPlan
from model import predict
from model.reference import CheatCheck, Reference, RepJudge, rep_twist
from vision.distance import distance_hint, user_distance_m
from vision.pose3d import shoulder_twist_3d


# ---------- 1. no TensorFlow on the Pi ----------

def test_classifier_uses_tflite_without_tensorflow(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)          # import tensorflow -> ImportError
    lite = tmp_path / "m.tflite"
    lite.write_bytes(b"x")
    monkeypatch.setattr("model.tflite_model.TFLiteModel", lambda path: ("lite", str(path)))
    assert predict.load_classifier(tmp_path / "none.keras", lite) == ("lite", str(lite))


def test_friendly_message_when_no_model(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(predict.ModelUnavailable, match="record a physio reference"):
        predict.load_classifier(tmp_path / "none.keras", tmp_path / "none.tflite")


def test_make_coach_does_not_crash_without_any_model(tmp_path, monkeypatch):
    from model.coach import make_coach
    from therapy.exercises import get_exercise
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setattr("model.reference.REF_DIR", tmp_path)
    monkeypatch.setattr(predict, "TFLITE_PATH", tmp_path / "none.tflite")
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "none.keras")
    coach, reason = make_coach(get_exercise("squat"), "nobody")
    assert coach is None and "record_reference" in reason


# ---------- 2. depth only when asked ----------

def test_oak_depth_is_off_by_default():
    from vision.camera import OakSource, WebcamSource, open_camera
    oak = open_camera("oak")
    assert isinstance(oak, OakSource) and oak.enable_depth is False and oak.q_depth is None
    assert open_camera("oak", enable_depth=True).enable_depth is True
    assert isinstance(open_camera("webcam", enable_depth=True), WebcamSource)

    frame = np.zeros((4, 4, 3), np.uint8)
    oak.pipeline = SimpleNamespace(isRunning=lambda: True)
    oak.q_rgb = SimpleNamespace(get=lambda: SimpleNamespace(getCvFrame=lambda: frame))
    rgb, depth = oak.read()
    assert rgb is frame and depth is None


def test_user_distance():
    depth = np.full((400, 640), 2400, np.uint16)
    lms = SimpleNamespace(landmark=[SimpleNamespace(x=.5, y=.5) for _ in range(33)])
    assert user_distance_m(depth, lms) == pytest.approx(2.4)
    assert user_distance_m(None, lms) is None
    assert distance_hint(2.4)[1] and "step back" in distance_hint(1.0)[0]
    assert "step closer" in distance_hint(3.6)[0] and not distance_hint(None)[1]


# ---------- 3. explicit cheat checks ----------

def test_shoulder_twist_angle():
    square = {11: np.array([.2, -.5, 0.]), 12: np.array([-.2, -.5, 0.])}
    assert shoulder_twist_3d(square) == pytest.approx(0)
    turned = {11: np.array([.2, -.5, -.2]), 12: np.array([-.2, -.5, .2])}      # left shoulder forward
    assert shoulder_twist_3d(turned) == pytest.approx(-45)
    assert shoulder_twist_3d({11: square[11]}) is None


def make_rep(lean=5.0, twist_deg=0.0, frames=30):
    """twist_deg: one angle for the whole rep, or one per frame (shoulders turning during the rep)."""
    rep = np.zeros((frames, 102), np.float32)
    rep[:, 2] = lean / 180
    lms = rep[:, 3:].reshape(frames, 33, 3)
    a = np.radians(np.broadcast_to(np.asarray(twist_deg, dtype=float), (frames,)))
    lms[:, 11] = np.stack([np.cos(a) * .5, np.full(frames, -1.2), np.sin(a) * .5], axis=1)
    lms[:, 12] = np.stack([-np.cos(a) * .5, np.full(frames, -1.2), -np.sin(a) * .5], axis=1)
    return rep


def test_cheat_check_lean_and_twist():
    upright = CheatCheck(np.stack([make_rep(5), make_rep(6), make_rep(4)]))
    assert upright.lean_limit == pytest.approx(21.0)          # 90th pct of 4/5/6 deg + 15
    assert upright.check(make_rep(5)) == (None, None)
    reason, part = upright.check(make_rep(35))
    assert part == "trunk" and "lean forward" in reason
    reason, part = upright.check(make_rep(5, twist_deg=np.linspace(0, 40, 30)))   # turns 40 deg during the rep
    assert part == "shoulders" and "twist" in reason
    assert rep_twist(make_rep(twist_deg=30))[0] == pytest.approx(30, abs=0.1)


def test_squat_lean_the_physio_accepted_is_not_a_cheat():
    deep = CheatCheck(np.stack([make_rep(30), make_rep(32), make_rep(28)]))
    assert deep.lean_limit > 40
    assert deep.check(make_rep(35)) == (None, None)
    assert deep.check(make_rep(60))[1] == "trunk"


def test_reference_coach_reports_cheat_and_game_does_not_count_it():
    from model.coach import ReferenceCoach
    from tests.test_reference import fake_body
    from therapy.exercises import get_exercise

    def encoder(X):
        z = np.ones((len(X), 4))
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    arm = get_exercise("arm_raise")
    ref = Reference("p", "arm_raise", np.stack([make_rep(3)] * 3), [90, 90, 90])
    judge = RepJudge(ref, encoder, threshold=0.5)
    coach = ReferenceCoach(arm, judge)
    up, down = fake_body(.47), fake_body(.22)
    for b in (up, down):
        b.trunk_lean = 40.0                                   # leaning the whole rep
    results = [coach.update(b, 60) for b in [down] * 3 + [up] * 10 + [down] * 2]
    result = [r for r in results if r][0]
    assert result.label == "cheat" and "lean forward" in result.message and result.part == "trunk"

    state = GameState(plan=LevelPlan(start_angle=60, goal_angle=90, lower_is_better=False))
    state.on_rep(result.label, result.best, result.message)
    assert state.steps == 0 and state.message == result.message


def test_body_calibration_remembers_standing_twist():
    from vision.body import BodyTracker
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=1.0) for _ in range(33)]
    for i, p in {11: (.2, -.5, -.05), 12: (-.2, -.5, .05), 23: (.1, 0, 0), 24: (-.1, 0, 0)}.items():
        lms[i] = SimpleNamespace(x=p[0], y=p[1], z=p[2], visibility=1.0)
    body = SimpleNamespace(results=SimpleNamespace(pose_world_landmarks=SimpleNamespace(landmark=lms)))
    tracker = BodyTracker.__new__(BodyTracker)              # no MediaPipe model needed
    tracker.up, tracker.twist0, tracker.calibrated = (0.0, -1.0, 0.0), 0.0, False
    assert tracker.calibrate(body) and tracker.twist0 == pytest.approx(shoulder_twist_3d(
        {11: np.array([.2, -.5, -.05]), 12: np.array([-.2, -.5, .05])}))
