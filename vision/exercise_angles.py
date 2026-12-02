"""
ReMotion - the one angle each exercise is measured by (3D, from MediaPipe world points).

    knee                smaller knee angle of the two legs (squat, sit to stand)
    shoulder abduction  angle between the trunk's "down" direction and the upper arm
                        (0 = arm hanging, 90 = straight out sideways)
    hip abduction       angle between the trunk's "down" direction and the leg (0 = standing)

"Down" is the line from the middle of the shoulders to the middle of the hips, so
leaning the whole body does not change these angles.

For exercises done one side at a time, side="left" or "right" picks that side;
otherwise the side that moved more is used.
"""
import numpy as np

from vision.pose3d import knee_angle_3d

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW = 11, 12, 13, 14
L_HIP, R_HIP, L_ANKLE, R_ANKLE = 23, 24, 27, 28
SIDES = {"left": (L_SHOULDER, L_ELBOW, L_HIP, L_ANKLE), "right": (R_SHOULDER, R_ELBOW, R_HIP, R_ANKLE)}


def _between(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def _trunk_down(points):
    if not all(j in points for j in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)):
        return None
    return (points[L_HIP] + points[R_HIP]) / 2 - (points[L_SHOULDER] + points[R_SHOULDER]) / 2


def shoulder_abduction(points, side):
    shoulder, elbow, _, _ = SIDES[side]
    down = _trunk_down(points)
    if down is None or shoulder not in points or elbow not in points:
        return None
    return _between(down, points[elbow] - points[shoulder])


def hip_abduction(points, side):
    _, _, hip, ankle = SIDES[side]
    down = _trunk_down(points)
    if down is None or hip not in points or ankle not in points:
        return None
    return _between(down, points[ankle] - points[hip])


def _pick(values, larger):
    known = [v for v in values if v is not None]
    if not known:
        return None
    return max(known) if larger else min(known)


def exercise_angle(exercise, points, side=None):
    """Angle (degrees) that the exercise is tracked by, or None if the joints are not visible."""
    sides = [side] if side in SIDES else list(SIDES)
    if exercise.angle == "knee":
        return _pick([knee_angle_3d(points, s.upper()) for s in sides], larger=False)
    if exercise.angle == "shoulder abduction":
        return _pick([shoulder_abduction(points, s) for s in sides], larger=True)
    if exercise.angle == "hip abduction":
        return _pick([hip_abduction(points, s) for s in sides], larger=True)
    raise ValueError(f"No angle function for '{exercise.angle}'")


def exercise_angle_sides(exercise, points):
    """(left, right) angle of the exercise's joint, each None if not visible."""
    return exercise_angle(exercise, points, "left"), exercise_angle(exercise, points, "right")
