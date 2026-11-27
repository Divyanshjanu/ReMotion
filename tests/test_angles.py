"""Unit tests for vision/angles.py. Run with: python -m pytest"""
import pytest

from vision.angles import joint_angle, symmetry_index, trunk_lean


def test_straight_leg_is_180():
    assert joint_angle((0, 0), (0, 1), (0, 2)) == pytest.approx(180, abs=0.01)


def test_right_angle_is_90():
    assert joint_angle((0, 0), (0, 1), (1, 1)) == pytest.approx(90, abs=0.01)


def test_works_in_3d():
    assert joint_angle((0, 0, 0), (0, 1, 0), (0, 1, 1)) == pytest.approx(90, abs=0.01)


def test_same_points_raise_error():
    with pytest.raises(ValueError):
        joint_angle((0, 0), (0, 0), (1, 1))


def test_symmetry_index_example():
    # Left knee 80, right knee 110 -> about 27%
    assert symmetry_index(80, 110) == pytest.approx(27.27, abs=0.01)


def test_symmetry_index_equal_sides_is_zero():
    assert symmetry_index(120, 120) == 0


def test_trunk_upright_is_zero():
    # Image pixels: shoulders straight above hips (smaller y = higher up)
    assert trunk_lean((0, 100), (20, 100), (0, 0), (20, 0)) == pytest.approx(0, abs=0.01)


def test_trunk_leaning_45_degrees():
    assert trunk_lean((0, 100), (0, 100), (100, 0), (100, 0)) == pytest.approx(45, abs=0.01)


def test_robust_low_ignores_glitches():
    from vision.angles import robust_low
    rep = [170, 150, 120, 100, 95, 92, 95, 100, 120, 150, 170]
    clean = robust_low(rep)
    glitchy = robust_low(rep + [6.9])            # one bad frame
    assert clean == glitchy                       # impossible value is dropped
    assert 90 < clean < 100


def test_robust_low_single_spike_below_floor_is_ignored():
    from vision.angles import robust_low
    assert robust_low([5, 10, 20]) is None
    assert robust_low([None, None]) is None


def test_robust_high():
    from vision.angles import robust_high
    lean = [3] * 30 + [80]                        # one spike
    assert robust_high(lean) < 10
