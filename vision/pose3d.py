"""
ReMotion - 3D joint positions from a 2D pose plus the OAK-D Pro depth map.

For every joint MediaPipe finds in the colour image (pixel u, v), we read the
depth Z at that pixel and turn it into a real 3D point in millimetres using the
camera's calibration (pinhole model):

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

Angles computed from these 3D points do not collapse when a limb points towards
the camera, which is exactly where 2D angles go wrong.
"""
import numpy as np

from vision.angles import joint_angle

DEPTH_PATCH = 4          # look at a 9x9 pixel box around each joint
MIN_DEPTH_MM = 300       # the OAK-D Pro cannot measure closer than about 30 cm
MAX_DEPTH_MM = 6000


def depth_at(depth_mm, u, v, half=DEPTH_PATCH):
    """Median depth (mm) around pixel (u, v), ignoring holes. None if no valid depth."""
    h, w = depth_mm.shape
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth_mm[max(0, v - half):v + half + 1, max(0, u - half):u + half + 1]
    valid = patch[(patch >= MIN_DEPTH_MM) & (patch <= MAX_DEPTH_MM)]
    return float(np.median(valid)) if valid.size else None


def deproject(u, v, z, intrinsics):
    """Pixel (u, v) at depth z (mm) -> 3D point (X, Y, Z) in mm, camera coordinates."""
    fx, fy, cx, cy = intrinsics
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=float)


def landmarks_3d(landmarks, depth_mm, intrinsics, min_visibility=0.6):
    """
    MediaPipe landmarks -> {index: 3D point in mm}. Joints that are not clearly
    visible, or have no depth, are left out.
    """
    h, w = depth_mm.shape
    points = {}
    for i, lm in enumerate(landmarks):
        if getattr(lm, "visibility", 1.0) < min_visibility:
            continue
        u, v = lm.x * w, lm.y * h
        z = depth_at(depth_mm, u, v)
        if z is not None:
            points[i] = deproject(u, v, z, intrinsics)
    return points


# MediaPipe landmark indices
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 25, 26, 27, 28


def knee_angle_3d(points, side):
    """3D knee angle in degrees for 'LEFT' or 'RIGHT', or None if a joint is missing."""
    hip, knee, ankle = (L_HIP, L_KNEE, L_ANKLE) if side == "LEFT" else (R_HIP, R_KNEE, R_ANKLE)
    if not all(j in points for j in (hip, knee, ankle)):
        return None
    return joint_angle(points[hip], points[knee], points[ankle])


def shoulder_twist_3d(points):
    """
    Rotation of the shoulder line around the vertical axis, in degrees (signed):
    0 = shoulders square to the camera; it grows when one shoulder comes forward
    (its z gets smaller than the other's). Uses MediaPipe world x and z. None if missing.
    """
    if L_SHOULDER not in points or R_SHOULDER not in points:
        return None
    d = points[L_SHOULDER] - points[R_SHOULDER]
    if abs(d[0]) < 1e-9 and abs(d[2]) < 1e-9:
        return None
    return float(np.degrees(np.arctan2(d[2], d[0])))


def wrap_deg(angle):
    """Angle difference(s) wrapped into [-180, 180) degrees (179 vs -179 is 2 degrees apart, not 358)."""
    return (np.asarray(angle, dtype=float) + 180.0) % 360.0 - 180.0


def trunk_vector_3d(points):
    """3D vector from the hip midpoint to the shoulder midpoint, or None."""
    needed = (L_HIP, R_HIP, L_SHOULDER, R_SHOULDER)
    if not all(j in points for j in needed):
        return None
    return (points[L_SHOULDER] + points[R_SHOULDER]) / 2 - (points[L_HIP] + points[R_HIP]) / 2


def trunk_lean_3d(points, up=(0.0, -1.0, 0.0)):
    """
    Trunk tilt in degrees, in 3D. Unlike the 2D version this also sees FORWARD
    lean (towards the camera).
    'up' is the upright direction. The default assumes a level camera; for a tilted
    camera, pass the trunk_vector_3d() measured while the person stands straight
    (calibration), and lean is then measured relative to that.
    """
    trunk = trunk_vector_3d(points)
    if trunk is None:
        return None
    up = np.asarray(up, dtype=float)
    cos = np.dot(trunk, up) / (np.linalg.norm(trunk) * np.linalg.norm(up) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def world_points(world_landmarks, min_visibility=0.6):
    """
    MediaPipe's own 3D estimate (pose_world_landmarks): metres, centred on the hips.
    It comes from a model trained on human bodies, so it can place a joint that is
    hidden behind the body (for example the hip in a front-facing squat), which a
    depth camera cannot see. Returns {index: 3D point} for confident joints.
    """
    if world_landmarks is None:
        return {}
    return {i: np.array([lm.x, lm.y, lm.z], dtype=float)
            for i, lm in enumerate(world_landmarks.landmark)
            if getattr(lm, "visibility", 1.0) >= min_visibility}
