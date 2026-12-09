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


def test_knee_from_phone():
    assert ac.knee_from_phone(90, 90) == pytest.approx(180)     # standing: thigh and shin vertical
    assert ac.knee_from_phone(0, 90) == pytest.approx(90)       # thigh flat, shin vertical
    assert ac.knee_from_phone(30, 60) == pytest.approx(90)      # 60 + 30 deg of bend
    with pytest.raises(ValueError):
        ac.knee_from_phone(120, 90)


def test_abduction_from_phone():
    assert ac.abduction_from_phone(90) == pytest.approx(0)      # arm hanging straight down
    assert ac.abduction_from_phone(0) == pytest.approx(90)      # arm horizontal
    assert ac.abduction_from_phone(30, above_horizontal=True) == pytest.approx(120)
    assert ac.abduction_from_phone(30) == pytest.approx(60)


def test_ask_reference_phone_and_goniometer():
    answers = iter(["60", "60"])
    assert ac.ask_reference("knee", "phone", ask=lambda _: next(answers)) == pytest.approx(120)
    answers = iter(["20", "y"])
    assert ac.ask_reference("shoulder_abduction", "phone", ask=lambda _: next(answers)) == pytest.approx(110)
    assert ac.ask_reference("hip_abduction", "phone", ask=lambda _: "70") == pytest.approx(20)
    assert ac.ask_reference("knee", "goniometer", ask=lambda _: "95") == 95.0
    assert ac.ask_reference("knee", "phone", ask=lambda _: "") is None
    assert ac.ask_reference("knee", "goniometer", ask=lambda _: "abc") is None


def test_report_names_the_tool(tmp_path):
    f = tmp_path / "check.csv"
    ac.save_row({"person": "ana", "joint": "knee", "side": "left", "goniometer": 90, "angle_3d": 92,
                 "angle_2d": 80, "std_3d": 1.0, "frames": 30, "tool": "phone"}, f)
    assert "Reference tools used: phone." in ac.report(f)
