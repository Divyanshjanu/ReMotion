"""Unit tests for vision/pose3d.py (no camera needed)."""
import numpy as np

from vision.angles import joint_angle
from vision.pose3d import (L_ANKLE, L_HIP, L_KNEE, deproject, depth_at, knee_angle_3d,
                           landmarks_3d, trunk_lean_3d)

INTR = (500.0, 500.0, 320.0, 200.0)     # fx, fy, cx, cy


def test_deproject_centre_and_offset():
    assert np.allclose(deproject(320, 200, 1000, INTR), [0, 0, 1000])
    assert np.allclose(deproject(420, 200, 1000, INTR), [200, 0, 1000])   # 100 px * 1000/500


def test_depth_at_ignores_holes():
    d = np.zeros((400, 640), np.uint16)
    d[195:206, 315:326] = 1500
    d[200, 320] = 0
    assert depth_at(d, 320, 200) == 1500
    assert depth_at(np.zeros((400, 640), np.uint16), 320, 200) is None
    assert depth_at(d, 9999, 200) is None


def test_3d_fixes_the_front_facing_squat():
    """
    Thigh pointing straight at the camera: in 2D the hip looks level with the knee,
    which gives a nonsense 2D angle. In 3D the real 90 degree bend is recovered.
    """
    knee = np.array([0.0, 0.0, 1500.0])
    hip = np.array([0.0, -50.0, 1050.0])      # 450 mm closer to the camera, slightly higher
    ankle = np.array([0.0, 450.0, 1450.0])    # shin pointing down
    real = joint_angle(hip, knee, ankle)

    def to_px(p):
        return np.array([INTR[2] + INTR[0] * p[0] / p[2], INTR[3] + INTR[1] * p[1] / p[2]])

    flat = joint_angle(to_px(hip), to_px(knee), to_px(ankle))
    assert 80 < real < 100
    assert abs(flat - real) > 40                 # 2D is badly wrong here
    points = {L_HIP: hip, L_KNEE: knee, L_ANKLE: ankle}
    assert abs(knee_angle_3d(points, "LEFT") - real) < 1e-6
    assert knee_angle_3d(points, "RIGHT") is None


def test_landmarks_3d_round_trip():
    class LM:
        def __init__(self, x, y, v=0.9):
            self.x, self.y, self.visibility = x, y, v

    depth = np.full((400, 640), 2000, np.uint16)
    lms = [LM(0.5, 0.5) for _ in range(33)]
    lms[5] = LM(0.5, 0.5, v=0.1)                 # hidden joint is skipped
    pts = landmarks_3d(lms, depth, INTR)
    assert 5 not in pts and len(pts) == 32
    assert np.allclose(pts[0], [0, 0, 2000])


def test_trunk_lean_3d_sees_forward_lean():
    hips = {23: np.array([-100.0, 0, 2000]), 24: np.array([100.0, 0, 2000])}
    upright = {**hips, 11: np.array([-100.0, -500, 2000]), 12: np.array([100.0, -500, 2000])}
    forward = {**hips, 11: np.array([-100.0, -354, 1646]), 12: np.array([100.0, -354, 1646])}
    assert trunk_lean_3d(upright) < 1
    assert 40 < trunk_lean_3d(forward) < 50       # leaning towards the camera


def test_calibration_removes_camera_tilt():
    from vision.pose3d import trunk_vector_3d
    # Camera tilted by ~28 degrees: an upright person looks tilted in camera coordinates
    hips = {23: np.array([-100.0, 0, 2000]), 24: np.array([100.0, 0, 2000])}
    tilted_upright = {**hips, 11: np.array([-100.0, -441, 2235]), 12: np.array([100.0, -441, 2235])}
    assert trunk_lean_3d(tilted_upright) > 20                     # uncalibrated: wrong
    up = trunk_vector_3d(tilted_upright)
    assert trunk_lean_3d(tilted_upright, up) < 1                  # calibrated: upright = 0


def test_world_points_filters_low_visibility():
    from vision.pose3d import world_points

    class LM:
        def __init__(self, v):
            self.x, self.y, self.z, self.visibility = 0.1, 0.2, 0.3, v

    class World:
        landmark = [LM(0.9), LM(0.2), LM(0.8)]

    pts = world_points(World())
    assert set(pts) == {0, 2}
    assert world_points(None) == {}
