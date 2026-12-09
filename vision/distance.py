"""
ReMotion - how far the user stands from the camera (OAK-D stereo depth, optional).

Median depth around the middle of the torso (between shoulders and hips), so it
works while the hips are hidden in a squat. Good range: 1.5 to 3.0 m.
"""
from vision.pose3d import depth_at

TORSO = (11, 12, 23, 24)
NEAR_M, FAR_M = 1.5, 3.0


def user_distance_m(depth_mm, image_landmarks, half=8):
    """Distance in metres to the torso centre, or None (no depth, no body, no valid pixels)."""
    if depth_mm is None or image_landmarks is None:
        return None
    lms = image_landmarks.landmark
    h, w = depth_mm.shape[:2]
    u = sum(lms[i].x for i in TORSO) / len(TORSO) * w
    v = sum(lms[i].y for i in TORSO) / len(TORSO) * h
    z = depth_at(depth_mm, u, v, half=half)
    return None if z is None else z / 1000.0


def distance_hint(metres, near=NEAR_M, far=FAR_M):
    """(text, ok) for the screen."""
    if metres is None:
        return "Distance: unknown", False
    if metres < near:
        return f"{metres:.1f} m: step back", False
    if metres > far:
        return f"{metres:.1f} m: step closer", False
    return f"{metres:.1f} m: good distance", True
