"""Unit tests for vision/smoothing.py."""
from vision.smoothing import RollingMedian


def test_single_spike_is_ignored():
    s = RollingMedian(window=5)
    out = [s.update("knee", v) for v in [170, 170, 30, 170, 170]]
    assert out[2] == 170          # the 30 deg glitch does not show


def test_real_change_comes_through():
    s = RollingMedian(window=5)
    for v in [170] * 5:
        s.update("knee", v)
    out = [s.update("knee", 90) for _ in range(3)]
    assert out[-1] == 90


def test_unknown_values_are_skipped():
    s = RollingMedian(window=3)
    assert s.update("knee", None) is None
    assert s.update("knee", 100) == 100
    assert s.update("knee", None) == 100


def test_names_are_independent():
    s = RollingMedian()
    s.update("left", 100)
    assert s.update("right", 50) == 50
