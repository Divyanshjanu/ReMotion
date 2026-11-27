"""Unit tests for model/augment.py. Run with: python -m pytest"""
import numpy as np

from model.augment import augment_dataset, mirror, scale, time_warp
from model.dataset import NUM_FEATURES


def sample(frames=30, seed=1):
    return np.random.default_rng(seed).normal(size=(frames, NUM_FEATURES))


def test_mirror_twice_gives_original():
    s = sample()
    assert np.allclose(mirror(mirror(s)), s)


def test_mirror_swaps_knees_and_keeps_trunk():
    s = sample()
    m = mirror(s)
    assert np.allclose(m[:, 0], s[:, 1]) and np.allclose(m[:, 1], s[:, 0])
    assert np.allclose(m[:, 2], s[:, 2])


def test_mirror_swaps_shoulders_and_flips_x():
    s = sample()
    m = mirror(s)
    left_shoulder_x = 3 + 11 * 3
    right_shoulder_x = 3 + 12 * 3
    assert np.allclose(m[:, left_shoulder_x], -s[:, right_shoulder_x])


def test_time_warp_keeps_start_and_end():
    s = sample()
    w = time_warp(s, np.random.default_rng(0))
    assert w.shape == s.shape
    assert np.allclose(w[0], s[0]) and np.allclose(w[-1], s[-1])


def test_scale_does_not_change_angles():
    s = sample()
    out = scale(s, np.random.default_rng(0))
    assert np.allclose(out[:, :3], s[:, :3])


def test_augment_dataset_sizes_and_labels():
    X = np.stack([sample(seed=i) for i in range(4)])
    y = np.array([0, 1, 2, 3])
    X2, y2 = augment_dataset(X, y, copies=5)
    assert len(X2) == len(y2) == 24
    assert np.array_equal(np.bincount(y2), [6, 6, 6, 6])
