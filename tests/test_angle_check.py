from types import SimpleNamespace

import numpy as np
import pytest

from experiments import angle_check as ac


def test_joint_value_2d_and_3d():
    pts3 = {23: np.array([.1, 0, 0]), 25: np.array([.1, .45, .1]), 27: np.array([.1, .9, 0.0])}
    assert ac.joint_value(pts3, "knee", "left") < 180
    pts2 = {k: v[:2] for k, v in pts3.items()}
    assert ac.joint_value(pts2, "knee", "left") == pytest.approx(180)    # the bend is hidden in 2D


def test_image_points_use_pixels():
    lms = SimpleNamespace(landmark=[SimpleNamespace(x=.5, y=.5, visibility=1.0),
                                    SimpleNamespace(x=.1, y=.1, visibility=0.1)])
    pts = ac.image_points(lms, 640, 480)
    assert list(pts) == [0] and np.allclose(pts[0], [320, 240])


def test_report(tmp_path):
    f = tmp_path / "check.csv"
    for g, a3, a2 in [(90, 92, 80), (120, 118, 110), (150, 151, 149)]:
        ac.save_row({"person": "ana", "joint": "knee", "side": "left", "goniometer": g, "angle_3d": a3,
                     "angle_2d": a2, "std_3d": 1.0, "frames": 30}, f)
    text = ac.report(f)
    assert "| knee | 3D | 3 | 1.7 |" in text and "| knee | 2D | 3 | 7.0 |" in text
