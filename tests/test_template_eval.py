import numpy as np
import pytest

from model import template_eval as te
from model.embedding import nearest_distance


def test_reference_groups_uses_first_correct_reps_in_order():
    keys = np.array(["a"] * 6 + ["b"] * 3)
    order = np.array([5, 4, 3, 2, 1, 0, 0, 1, 2])
    ok = np.array([True, True, False, True, True, True, True, True, True])
    groups = te.reference_groups(keys, order, ok)
    assert len(groups) == 1                     # 'b' has no bad rep -> skipped
    ref, test = groups[0]
    assert list(ref) == [5, 4, 3]               # earliest three correct reps
    assert sorted(test) == [0, 1, 2]


def test_auc_and_threshold():
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    bad = np.array([False, False, False, True, True])
    assert te.auc(score, bad) == 1.0
    assert te.auc(-score, bad) == 0.0
    t = te.fit_threshold(score, bad)
    assert 0.3 <= t < 0.8
    assert te.balanced_accuracy(score > t, bad) == 1.0
    lo, hi = te.bootstrap_auc(score, bad, np.arange(5), runs=50)
    assert 0 <= lo <= hi <= 1


def test_dtw_ignores_small_time_shift():
    t = np.linspace(0, np.pi, 30)
    a = np.sin(t)[:, None]
    shifted = np.sin(np.clip(t - 0.2, 0, None))[:, None]
    other = np.cos(t)[:, None]
    assert te.dtw(a, shifted) < te.dtw(a, other)
    assert te.dtw(a, shifted) < np.linalg.norm(a - shifted) * 30


def test_nearest_distance():
    ref = np.array([[1.0, 0.0], [0.0, 1.0]])
    z = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert nearest_distance(z, ref) == pytest.approx([0.0, np.sqrt(2)])


def test_supcon_loss_prefers_grouped_embeddings():
    tf = pytest.importorskip("tensorflow")
    from model.embedding import supcon_loss
    y = tf.constant([0, 0, 1, 1])
    grouped = tf.constant([[1.0, 0], [1, 0.1], [0, 1], [0.1, 1]])
    mixed = tf.constant([[1.0, 0], [0, 1], [1, 0.1], [0.1, 1]])
    assert float(supcon_loss(grouped, y)) < float(supcon_loss(mixed, y))
