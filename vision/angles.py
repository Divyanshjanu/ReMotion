"""
ReMotion - joint angle math.
Works with 2D points (x, y) from a webcam and 3D points (x, y, z) from the OAK-D Pro.
"""
import numpy as np


def joint_angle(a, b, c):
    """Angle at point b (in degrees) formed by points a-b-c. Works in 2D or 3D."""
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    ba, bc = a - b, c - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm == 0:
        raise ValueError("Two of the points are the same, so the angle is undefined.")
    cos = np.dot(ba, bc) / norm
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def symmetry_index(left_angle, right_angle):
    """
    Left vs right difference as a percentage of the larger angle.
    0% means both sides move the same; a bigger number means a bigger gap.
    """
    larger = max(left_angle, right_angle)
    if larger == 0:
        return 0.0
    return abs(left_angle - right_angle) / larger * 100.0


def midpoint(p, q):
    """Point halfway between p and q."""
    return (np.asarray(p, float) + np.asarray(q, float)) / 2.0


def trunk_lean(left_hip, right_hip, left_shoulder, right_shoulder, up=(0.0, -1.0)):
    """
    How far the trunk (hip midpoint -> shoulder midpoint) tilts away from vertical, in degrees.
    0 = standing straight. Used by the cheat detector to catch leaning forward.
    'up' is the vertical direction: (0, -1) for image pixels, where y grows downwards.
    For 3D points pass a 3D vector, for example (0, -1, 0).
    """
    trunk = midpoint(left_shoulder, right_shoulder) - midpoint(left_hip, right_hip)
    up = np.asarray(up, float)
    norm = np.linalg.norm(trunk) * np.linalg.norm(up)
    if norm == 0:
        raise ValueError("Hips and shoulders are at the same point.")
    cos = np.dot(trunk, up) / norm
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
