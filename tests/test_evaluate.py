import numpy as np

from model.dataset import CLASSES
from model.evaluate import (CHEAT, CORRECT, IDLE, INCORRECT, RuleBaseline, confusion,
                            group_by_person, macro_f1, per_class)


def fake_reps(knee_min, lean_max, n_feat=102, frames=30):
    X = np.zeros((len(knee_min), frames, n_feat), dtype=np.float32)
    for i, (k, l) in enumerate(zip(knee_min, lean_max)):
        curve = np.linspace(175, k, frames // 2).tolist() + np.linspace(k, 175, frames - frames // 2).tolist()
        X[i, :, 0] = X[i, :, 1] = np.array(curve) / 180
        X[i, :, 2] = l / 180
    return X


def test_metrics():
    m = confusion([0, 1, 1, 2], [0, 1, 2, 2])
    p, r, f1 = per_class(m)
    assert m.sum() == 4 and r[1] == 0.5 and p[2] == 0.5
    assert 0 < macro_f1(m) < 1
    assert macro_f1(confusion([0, 1], [0, 1])) == 1.0


def test_rule_learns_depth_and_lean():
    knee = [175, 172, 90, 85, 130, 135, 90, 88]
    lean = [5, 5, 15, 18, 15, 12, 50, 55]
    y = np.array([IDLE, IDLE, CORRECT, CORRECT, INCORRECT, INCORRECT, CHEAT, CHEAT])
    X = fake_reps(knee, lean)
    rule = RuleBaseline().fit(X, y)
    assert (rule.predict(X) == y).all()
    assert "cheat lean" in rule.describe()


def test_group_by_person(tmp_path):
    for name in ["squat_aradhya_20261128_1.csv", "squat_aradhya_20261128_2.csv",
                 "squat_mirza_20261128_3.csv", "squat_20261128_221828.csv"]:
        (tmp_path / name).write_text("x")
    groups = group_by_person(str(tmp_path / "squat_*.csv"))
    assert len(groups["aradhya"]) == 2 and len(groups["mirza"]) == 1
    assert any(k.startswith("file:") for k in groups)
    assert len(CLASSES) == 4
