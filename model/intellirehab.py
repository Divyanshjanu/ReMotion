"""
ReMotion - load the public IntelliRehabDS dataset in ReMotion's own feature format.

IntelliRehabDS (Miron et al., 2021, Data 6(5):46, CC BY 4.0,
https://doi.org/10.5281/zenodo.4610859): Kinect v2 skeletons of 15 patients and
14 healthy people doing 9 arm / shoulder rehab gestures. Every file is ONE rep,
labelled correct (1) or incorrect (2) by two physio annotators.

Kinect gives 25 joints; ReMotion uses MediaPipe's 33 landmarks. Each MediaPipe
slot is filled with the matching Kinect joint (face points use the head, heels
use the ankles), and Kinect's axes are flipped to MediaPipe's world axes
(x: Kinect is mirrored, y: Kinect points up, MediaPipe down). After that the
exact same features as our own recordings are computed: knee angles, trunk lean
and 33 hip-centred points, resampled to 30 frames.

Put the unzipped data here (it is not committed to git):
    data/public/intellirehab/SkeletonData/Simplified/*.txt
"""
import glob
from pathlib import Path

import numpy as np

from model.dataset import NUM_FEATURES, REP_SIZE, fill_gaps, landmark_features, resample
from vision.pose3d import knee_angle_3d, trunk_lean_3d

DEFAULT_FOLDER = "data/public/intellirehab/SkeletonData/Simplified"
GESTURES = ["elbow_flexion_left", "elbow_flexion_right", "shoulder_flexion_left",
            "shoulder_flexion_right", "shoulder_abduction_left", "shoulder_abduction_right",
            "shoulder_forward_elevation", "side_tap_left", "side_tap_right"]

KINECT = ["SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft",
          "HandLeft", "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HipLeft",
          "KneeLeft", "AnkleLeft", "FootLeft", "HipRight", "KneeRight", "AnkleRight",
          "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight"]

# MediaPipe landmark index -> Kinect joint name
MEDIAPIPE_FROM_KINECT = {i: "Head" for i in range(11)}          # nose, eyes, ears, mouth
MEDIAPIPE_FROM_KINECT.update({
    11: "ShoulderLeft", 12: "ShoulderRight", 13: "ElbowLeft", 14: "ElbowRight",
    15: "WristLeft", 16: "WristRight", 17: "HandLeft", 18: "HandRight",
    19: "HandTipLeft", 20: "HandTipRight", 21: "ThumbLeft", 22: "ThumbRight",
    23: "HipLeft", 24: "HipRight", 25: "KneeLeft", 26: "KneeRight",
    27: "AnkleLeft", 28: "AnkleRight", 29: "AnkleLeft", 30: "AnkleRight",
    31: "FootLeft", 32: "FootRight"})
ORDER = [KINECT.index(MEDIAPIPE_FROM_KINECT[i]) for i in range(33)]
AXES = np.array([-1.0, -1.0, 1.0])     # Kinect (x, y up, z) -> MediaPipe world (x, y down, z)


def parse_name(path):
    """'101_18_0_1_1_stand.txt' -> dict(subject, gesture, rep, correct, position)."""
    parts = Path(path).stem.split("_")
    return {"subject": parts[0], "gesture": int(parts[2]), "rep": int(parts[3]),
            "label": int(parts[4]), "position": "_".join(parts[5:])}


def read_frames(path):
    """One file -> [frames, 25, 3] Kinect points in metres (rows that are not 75 numbers are skipped)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        values = [v for v in line.strip().rstrip(",").split(",") if v != ""]
        if len(values) == 75:
            rows.append([float(v) for v in values])
    return np.array(rows).reshape(-1, 25, 3)


def kinect_to_mediapipe(frames):
    """[frames, 25, 3] Kinect -> [frames, 33, 3] in MediaPipe world axes."""
    return frames[:, ORDER, :] * AXES


def _safe(fn, *args):
    """Angle in degrees, or NaN if joints are missing or sit on top of each other."""
    try:
        value = fn(*args)
    except ValueError:
        return np.nan
    return np.nan if value is None else value


def frame_features(pts):
    """33 x 3 MediaPipe-style points -> the same feature vector as model/dataset.py."""
    points = {i: p for i, p in enumerate(pts) if np.any(p != 0)}   # (0,0,0) = not tracked
    angles = np.array([_safe(knee_angle_3d, points, "LEFT"), _safe(knee_angle_3d, points, "RIGHT"),
                       _safe(trunk_lean_3d, points)]) / 180.0
    return np.concatenate([angles, landmark_features(pts)])


def rep_sample(path, size=REP_SIZE):
    """One file (= one rep) -> [size, NUM_FEATURES], or None if it is too short."""
    frames = read_frames(path)
    if len(frames) < 8:
        return None
    pts = kinect_to_mediapipe(frames)
    feats = fill_gaps(np.stack([frame_features(p) for p in pts]))
    return resample(feats, size).astype(np.float32)


def load(folder=DEFAULT_FOLDER):
    """
    Returns X [n, 30, 102], gesture [n], correct [n] (1 = correct, 0 = incorrect), subject [n].
    Files with label 3 (not decided) are skipped.
    """
    data = load_table(folder)
    return data["X"], data["gesture"], data["correct"], data["subject"]


def load_table(folder=DEFAULT_FOLDER):
    """Like load(), as a dict that also has 'session' and 'rep' (the order reps were done in)."""
    paths = sorted(glob.glob(str(Path(folder) / "*.txt")))
    if not paths:
        raise FileNotFoundError(f"No IntelliRehabDS files in {folder}. Unzip SkeletonData.zip into data/public/intellirehab/")
    X, gesture, correct, subject, session, rep = [], [], [], [], [], []
    for path in paths:
        info = parse_name(path)
        if info["label"] not in (1, 2):
            continue
        sample = rep_sample(path)
        if sample is None:
            continue
        X.append(sample)
        gesture.append(info["gesture"])
        correct.append(1 if info["label"] == 1 else 0)
        subject.append(info["subject"])
        session.append(Path(path).stem.split("_")[1])
        rep.append(info["rep"])
    assert X[0].shape[1] == NUM_FEATURES
    return {"X": np.stack(X), "gesture": np.array(gesture), "correct": np.array(correct),
            "subject": np.array(subject), "session": np.array(session), "rep": np.array(rep)}
