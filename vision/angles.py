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
    SI = |L - R| / max(L, R) x 100, for any joint angle (knee, shoulder, hip).
    0% means both sides move the same; a bigger number means a bigger gap.
    None if either side is unknown.
    """
    if left_angle is None or right_angle is None:
        return None
    larger = max(abs(left_angle), abs(right_angle))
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


MIN_REAL_KNEE_ANGLE = 25.0   # a knee cannot really bend tighter than this in a squat
                             # (also the squat's max_peak in therapy/exercises.py: one floor for both)


def robust_low(values, percentile=10, floor=MIN_REAL_KNEE_ANGLE):
    """
    The 'deepest' angle of a rep, ignoring glitches.
    Drops impossible values (below 'floor') and takes a low percentile instead of
    the single minimum, so one bad pose frame cannot fake a super-deep bend.
    Returns None if nothing usable is left.
    """
    vals = np.asarray([v for v in values if v is not None and v >= floor], dtype=float)
    if len(vals) == 0:
        return None
    return float(np.percentile(vals, percentile))


def robust_high(values, percentile=90):
    """The 'worst' high value of a rep (for trunk lean), ignoring single-frame spikes."""
    vals = np.asarray([v for v in values if v is not None], dtype=float)
    if len(vals) == 0:
        return None
    return float(np.percentile(vals, percentile))
