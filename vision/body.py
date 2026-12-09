"""
ReMotion - one body tracker for every program.

Runs MediaPipe Pose on a frame and returns the angles ReMotion uses, computed
from MediaPipe's world 3D landmarks (the method that won our evaluation, see
docs/evaluation.md):
    left_knee, right_knee   knee angles in degrees
    trunk_lean              trunk tilt from upright, in degrees (calibrate with C)
    shoulder_twist          shoulder line turned away from square, in degrees
                            (relative to the calibrated standing pose)

Usage:
    tracker = BodyTracker()
    body = tracker.process(bgr_frame)     # None if no person
    tracker.calibrate(body)               # while standing straight
    tracker.draw(bgr_frame, body)
"""
from dataclasses import dataclass

import cv2
import mediapipe as mp

from vision.pose3d import (knee_angle_3d, shoulder_twist_3d, trunk_lean_3d, trunk_vector_3d,
                           world_points, wrap_deg)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

DEFAULT_UP = (0.0, -1.0, 0.0)    # MediaPipe world: x right, y down, origin between the hips


@dataclass
class Body:
    image_landmarks: object      # normalised image coordinates (for drawing)
    world_landmarks: list        # 33 landmarks in metres (for features and angles)
    left_knee: float | None
    right_knee: float | None
    trunk_lean: float | None
    results: object              # raw MediaPipe result
    shoulder_twist: float | None = None

    @property
    def knee(self):
        """The more bent knee (what rep detection uses), or None."""
        known = [a for a in (self.left_knee, self.right_knee) if a is not None]
        return min(known) if known else None


class BodyTracker:
    def __init__(self, min_detection=0.5, min_tracking=0.5):
        self.pose = mp_pose.Pose(min_detection_confidence=min_detection,
                                  min_tracking_confidence=min_tracking)
        self.up = DEFAULT_UP
        self.twist0 = 0.0            # shoulder twist while standing (set by calibrate)
        self.calibrated = False

    def process(self, bgr):
        res = self.pose.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_landmarks or not res.pose_world_landmarks:
            return None
        pts = world_points(res.pose_world_landmarks)
        twist = shoulder_twist_3d(pts)
        return Body(image_landmarks=res.pose_landmarks,
                    world_landmarks=list(res.pose_world_landmarks.landmark),
                    left_knee=knee_angle_3d(pts, "LEFT"),
                    right_knee=knee_angle_3d(pts, "RIGHT"),
                    trunk_lean=trunk_lean_3d(pts, self.up),
                    results=res,
                    shoulder_twist=None if twist is None else abs(float(wrap_deg(twist - self.twist0))))

    def calibrate(self, body):
        """Remember the current trunk direction as upright (0 degrees). Returns True on success."""
        if body is None:
            return False
        pts = world_points(body.results.pose_world_landmarks)
        ref = trunk_vector_3d(pts)
        if ref is None:
            return False
        twist = shoulder_twist_3d(pts)
        self.up, self.calibrated = tuple(ref), True
        self.twist0 = twist if twist is not None else 0.0
        return True

    @staticmethod
    def draw(frame, body):
        if body is not None:
            mp_draw.draw_landmarks(frame, body.image_landmarks, mp_pose.POSE_CONNECTIONS)

    def close(self):
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
