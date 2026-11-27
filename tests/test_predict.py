"""Unit tests for model/predict.py, using a fake model (no TensorFlow needed)."""
import numpy as np

from model.dataset import CLASSES, NUM_FEATURES, REP_SIZE
from model.predict import RepClassifier, live_features


class FakeModel:
    """Always answers 'correct' with 80% confidence and records what it was given."""
    def __init__(self):
        self.inputs = []

    def __call__(self, x, training=False):
        self.inputs.append(x)
        probs = np.zeros((len(x), len(CLASSES)))
        probs[:, CLASSES.index("correct")] = 0.8
        probs[:, CLASSES.index("idle")] = 0.2
        return probs


class LM:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def frame():
    return np.ones(NUM_FEATURES)


def test_rep_is_classified_when_it_ends():
    model = FakeModel()
    clf = RepClassifier(model=model)
    knees = [170] * 5 + list(np.linspace(160, 90, 15)) + list(np.linspace(90, 159, 15)) + [170]
    results = [r for r in (clf.update(frame(), k) for k in knees) if r]
    assert results == [("correct", 0.8)]
    assert model.inputs[0].shape == (1, REP_SIZE, NUM_FEATURES)


def test_short_dip_is_not_a_rep():
    clf = RepClassifier(model=FakeModel())
    knees = [170, 150, 150, 170]
    assert all(clf.update(frame(), k) is None for k in knees)
    assert clf.results == []


def test_missing_values_are_filled():
    model = FakeModel()
    clf = RepClassifier(model=model)
    clf.update(frame(), 170)
    gap = np.full(NUM_FEATURES, np.nan)
    for k in [150] * 10:
        clf.update(gap, k)
    clf.update(frame(), 170)
    assert not np.isnan(model.inputs[0]).any()


def test_live_features_match_training_shape():
    lms = [LM(0.5, 0.5) for _ in range(33)]
    lms[11], lms[12] = LM(0.4, 0.3), LM(0.6, 0.3)
    lms[23], lms[24] = LM(0.45, 0.5), LM(0.55, 0.5)
    f = live_features(lms, 170.0, None, 5.0)
    assert f.shape == (NUM_FEATURES,)
    assert np.isnan(f[1])            # unknown right knee stays unknown
    assert abs(f[0] - 170 / 180) < 1e-9


def test_summary_counts():
    clf = RepClassifier(model=FakeModel())
    clf.results = [("correct", 0.9), ("cheat", 0.7), ("correct", 0.6)]
    assert clf.summary()["correct"] == 2 and clf.summary()["cheat"] == 1
