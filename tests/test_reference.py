from types import SimpleNamespace

import numpy as np
import pytest

from cloud.session import SessionLog
from game.game import GameState
from game.levels import LevelPlan
from model import coach as coach_mod
from model.reference import (Reference, RepJudge, RepSegmenter, load_reference, reference_path,
                             worst_part)
from therapy.exercises import get_exercise
from vision.exercise_angles import exercise_angle, hip_abduction, shoulder_abduction

# A standing body in MediaPipe world axes (metres, y down, person's left at +x)
STAND = {0: (0, -.65, 0), 11: (.2, -.5, 0), 12: (-.2, -.5, 0), 13: (.22, -.25, 0), 14: (-.22, -.25, 0),
         15: (.23, 0, 0), 16: (-.23, 0, 0), 23: (.1, 0, 0), 24: (-.1, 0, 0), 25: (.1, .45, 0),
         26: (-.1, .45, 0), 27: (.1, .9, 0), 28: (-.1, .9, 0)}


def points(**moves):
    pts = {i: np.array(p, dtype=float) for i, p in STAND.items()}
    for i, p in moves.items():
        pts[int(i[1:])] = np.array(p, dtype=float)
    return pts


def test_exercise_angles():
    pts = points()
    assert shoulder_abduction(pts, "left") == pytest.approx(0, abs=6)
    assert hip_abduction(pts, "left") == pytest.approx(0, abs=6)
    raised = points(j13=(.47, -.5, 0))                            # left elbow straight out sideways
    assert shoulder_abduction(raised, "left") == pytest.approx(90, abs=6)
    assert exercise_angle(get_exercise("arm_raise"), raised) == pytest.approx(90, abs=6)
    assert exercise_angle(get_exercise("arm_raise"), raised, side="right") < 10
    leg = points(j27=(.1 + .9 * np.sin(np.radians(30)), .9 * np.cos(np.radians(30)), 0))
    assert exercise_angle(get_exercise("side_leg_raise"), leg) == pytest.approx(30, abs=4)
    assert exercise_angle(get_exercise("squat"), pts) == pytest.approx(180, abs=1)
    assert exercise_angle(get_exercise("arm_raise"), {}) is None


def test_segmenter_any_exercise():
    arm = get_exercise("arm_raise")
    seg = RepSegmenter(arm)
    angles = [5] * 5 + list(np.linspace(35, 95, 10)) + list(np.linspace(95, 35, 10)) + [5] * 3
    out = [seg.update(np.full(102, float(i)), a) for i, a in enumerate(angles)]
    reps = [o for o in out if o is not None]
    assert len(reps) == 1
    rep, best = reps[0]
    assert rep.shape == (30, 102) and best > 85
    short = RepSegmenter(arm)
    assert all(short.update(np.zeros(102), a) is None for a in [5, 50, 50, 5])   # too short


def test_reference_round_trip(tmp_path):
    ref = Reference("Ravi K", "arm_raise", np.random.rand(3, 30, 102).astype(np.float32), [90, 92, 88], "left")
    path = ref.save(tmp_path)
    assert path == reference_path("ravi k", "arm_raise", tmp_path)
    again = load_reference("RAVI K", "arm_raise", tmp_path)
    assert again.peaks == [90, 92, 88] and again.side == "left"
    assert np.allclose(again.reps, ref.reps)
    assert load_reference("nobody", "arm_raise", tmp_path) is None


def fake_encoder(X):
    """Embedding = mean trunk landmark position: easy to reason about in tests."""
    z = np.asarray(X)[:, :, 3:].mean(axis=1)[:, :4] + 1e-3
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def test_worst_part_and_judge():
    base = np.zeros((30, 102), np.float32)
    base[:, 3:] = 0.1
    bent = base.copy()
    lms = bent[:, 3:].reshape(30, 33, 3)
    lms[:, [11, 12, 23, 24], 2] += 2.0                       # trunk moved a lot
    assert worst_part(bent, base) == "trunk"

    ref = Reference("p", "squat", np.stack([base, base, base]), [90, 90, 90])
    judge = RepJudge(ref, fake_encoder, threshold=0.2)
    assert judge.judge(base).form_ok
    off = base.copy()
    off[:, 3:7] = [1.0, -1.0, 0.0, 0.5]
    verdict = judge.judge(off)
    assert not verdict.form_ok and verdict.part is not None
    assert RepJudge(ref, fake_encoder, threshold=0.2, strictness=2).threshold == pytest.approx(0.1)


def test_levels_and_game_for_raises():
    plan = LevelPlan(start_angle=45, goal_angle=60, step=5, reps_per_level=1, lower_is_better=False)
    assert plan.target == 45 and plan.reached(50) and not plan.reached(40)
    assert plan.record_rep(50) and plan.target == 50
    state = GameState(plan=plan)
    state.on_rep("form", 70, "Check your trunk")
    assert state.message == "Check your trunk" and state.steps == 0
    state.on_rep("correct", 70)
    assert state.steps == 1 and state.stars == 1
    assert LevelPlan().target == 120                           # squat default unchanged


def test_session_log_best_for_raises():
    log = SessionLog("arm_raise", "ravi")
    log.add_rep("correct", 0.9, best=80, distance=0.2)
    log.add_rep("correct", 0.9, best=95)
    log.add_rep("form", 0.3, best=99, part="trunk")
    s = log.summary()
    assert s["best_depth"] == 95 and s["reps_form"] == 1 and s["reps"][2]["part"] == "trunk"
    squat = SessionLog("squat")
    squat.add_rep("correct", 0.9, 100, 95)
    assert squat.summary()["best_depth"] == 95


def fake_body(elbow_x):
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=1.0) for _ in range(33)]
    for i, (x, y, z) in STAND.items():
        lms[i] = SimpleNamespace(x=x, y=y, z=z, visibility=1.0)
    lms[13] = SimpleNamespace(x=elbow_x, y=-.5 if elbow_x > .3 else -.25, z=0, visibility=1.0)
    res = SimpleNamespace(pose_world_landmarks=SimpleNamespace(landmark=lms))
    return SimpleNamespace(world_landmarks=lms, results=res, left_knee=178.0, right_knee=178.0,
                           trunk_lean=2.0, knee=178.0)


def test_reference_coach_labels(tmp_path, monkeypatch):
    arm = get_exercise("arm_raise")
    up, down = fake_body(.47), fake_body(.22)

    class Judge:
        def __init__(self, ok):
            self.ok = ok

        def judge(self, rep):
            from model.reference import Verdict
            return Verdict(self.ok, 0.1 if self.ok else 0.9, 0.5, None if self.ok else "left arm")

    def run(ok, target):
        c = coach_mod.ReferenceCoach(arm, Judge(ok))
        results = [c.update(b, target) for b in [down] * 3 + [up] * 10 + [down] * 2]
        return [r for r in results if r][0]

    assert run(True, 80).label == "correct"
    assert run(True, 120).label == "incorrect"
    bad = run(False, 80)
    assert bad.label == "form" and bad.message == "Check your left arm"

    monkeypatch.setattr("model.reference.REF_DIR", tmp_path)
    coach, reason = coach_mod.make_coach(arm, "nobody")
    assert coach is None and "record_reference" in reason


def test_noise_and_misread_reps_are_ignored():
    arm = get_exercise("arm_raise")
    seg = RepSegmenter(arm)
    wiggle = [5] * 3 + [33, 35, 34, 36, 33, 35, 34, 33, 35] + [5] * 3      # never reaches 40 deg
    glitch = [5] * 3 + [165] * 10 + [5] * 3                                 # impossible arm angle
    out = [seg.update(np.zeros(102), a) for a in wiggle + glitch]
    assert all(o is None for o in out) and seg.ignored == 2
    squat = get_exercise("squat")
    assert squat.plausible(95) and squat.plausible(145) and not squat.plausible(155)


def test_reference_consistency():
    from model.reference import consistent
    assert consistent([86, 84, 87]) is None
    assert consistent([165, 55, 86]) in (0, 1)
    assert consistent([86, 84]) is None


def test_terminal_keys():
    import io
    import time
    from vision.terminal_keys import TerminalKeys
    keys = TerminalKeys(io.StringIO("\nr\nQuit\n"))
    time.sleep(0.1)
    assert [keys.get() for _ in range(4)] == ["s", "r", "q", None]
