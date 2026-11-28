"""Unit tests for vision/body.py using a fake MediaPipe result (no camera needed)."""
import numpy as np

from vision.body import Body, BodyTracker


class LM:
    def __init__(self, x, y, z=0.0, v=0.9):
        self.x, self.y, self.z, self.visibility = x, y, z, v


class Landmarks:
    def __init__(self, pts):
        self.landmark = pts


def standing_world(lean_forward=0.0):
    """33 world landmarks (metres, hips at origin, y down)."""
    pts = [LM(0, 0) for _ in range(33)]
    pts[23], pts[24] = LM(-0.1, 0), LM(0.1, 0)                          # hips
    pts[11], pts[12] = LM(-0.15, -0.5, -lean_forward), LM(0.15, -0.5, -lean_forward)
    pts[25], pts[26] = LM(-0.1, 0.45), LM(0.1, 0.45)                    # knees
    pts[27], pts[28] = LM(-0.1, 0.9), LM(0.1, 0.9)                      # ankles
    return Landmarks(pts)


class FakeResult:
    def __init__(self, world):
        self.pose_landmarks = Landmarks([LM(0.5, 0.5) for _ in range(33)])
        self.pose_world_landmarks = world


def make_body(tracker, world):
    from vision.pose3d import knee_angle_3d, trunk_lean_3d, world_points
    res = FakeResult(world)
    pts = world_points(world)
    return Body(res.pose_landmarks, list(world.landmark), knee_angle_3d(pts, "LEFT"),
                knee_angle_3d(pts, "RIGHT"), trunk_lean_3d(pts, tracker.up), res)


def test_standing_knees_are_straight():
    tracker = BodyTracker.__new__(BodyTracker)
    tracker.up, tracker.calibrated = (0.0, -1.0, 0.0), False
    body = make_body(tracker, standing_world())
    assert abs(body.left_knee - 180) < 1 and abs(body.right_knee - 180) < 1
    assert body.trunk_lean < 1
    assert body.knee == min(body.left_knee, body.right_knee)


def test_calibration_makes_current_posture_zero():
    tracker = BodyTracker.__new__(BodyTracker)
    tracker.up, tracker.calibrated = (0.0, -1.0, 0.0), False
    tilted = make_body(tracker, standing_world(lean_forward=0.2))
    assert tilted.trunk_lean > 15
    assert tracker.calibrate(tilted) and tracker.calibrated
    again = make_body(tracker, standing_world(lean_forward=0.2))
    assert again.trunk_lean < 1
    assert tracker.calibrate(None) is False


def test_knee_is_none_when_legs_missing():
    body = Body(None, [], None, None, None, None)
    assert body.knee is None
