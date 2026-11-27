"""
ReMotion - turn recorded CSV sessions into training windows for the 1D-CNN.

Each frame becomes a feature vector:
  - 3 angles (left knee, right knee, trunk lean), scaled to 0..1
  - 33 landmarks (x, y, z), centred on the hips and scaled by shoulder width,
    so it does not matter where you stand or how tall you are

Frames are then cut into overlapping windows (default 30 frames = about 1 second
at 30 FPS). Each window gets the label that most of its frames have.
"""
import csv
import glob
from pathlib import Path

import numpy as np

from model.recorder import ANGLE_COLUMNS, NUM_LANDMARKS

CLASSES = ["idle", "correct", "incorrect", "cheat"]
LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER = 23, 24, 11, 12
NUM_FEATURES = len(ANGLE_COLUMNS) + NUM_LANDMARKS * 3


def to_float(cell):
    """CSV cell -> float, or NaN if it is empty."""
    return float(cell) if cell != "" else np.nan


def frame_features(row):
    """One CSV row -> feature vector of length NUM_FEATURES (NaN where unknown)."""
    angles = np.array([to_float(row[c]) for c in ANGLE_COLUMNS]) / 180.0

    pts = np.array([[to_float(row[f"lm{i}_{k}"]) for k in ("x", "y", "z")]
                    for i in range(NUM_LANDMARKS)])
    hip_centre = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2
    shoulder_width = np.linalg.norm(pts[LEFT_SHOULDER, :2] - pts[RIGHT_SHOULDER, :2])
    if not np.isfinite(shoulder_width) or shoulder_width < 1e-6:
        pts = np.full_like(pts, np.nan)
    else:
        pts = (pts - hip_centre) / shoulder_width

    return np.concatenate([angles, pts.ravel()])


def fill_gaps(features):
    """Fill missing values with the last known value, and any leftover with 0."""
    out = features.copy()
    for t in range(1, len(out)):
        missing = np.isnan(out[t])
        out[t, missing] = out[t - 1, missing]
    return np.nan_to_num(out, nan=0.0)


def load_session(path):
    """Read one CSV -> (features [frames, NUM_FEATURES], labels [frames])."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return np.empty((0, NUM_FEATURES)), np.empty(0, dtype=int)
    features = fill_gaps(np.stack([frame_features(r) for r in rows]))
    labels = np.array([CLASSES.index(r["label"]) for r in rows])
    return features, labels


def make_windows(features, labels, window=30, stride=5, min_purity=0.8):
    """
    Cut one session into overlapping windows.
    A window is kept only if at least 'min_purity' of its frames share one label,
    so windows that span a label change (for example correct -> cheat) are skipped.
    """
    X, y = [], []
    for start in range(0, len(features) - window + 1, stride):
        counts = np.bincount(labels[start:start + window], minlength=len(CLASSES))
        if counts.max() / window >= min_purity:
            X.append(features[start:start + window])
            y.append(int(counts.argmax()))
    if not X:
        return np.empty((0, window, NUM_FEATURES)), np.empty(0, dtype=int)
    return np.stack(X).astype(np.float32), np.array(y)


def build_dataset(pattern="data/raw/*.csv", window=30, stride=5):
    """Load every matching CSV and return all windows: X [N, window, features], y [N]."""
    Xs, ys = [], []
    for path in sorted(glob.glob(pattern)):
        X, y = make_windows(*load_session(path), window=window, stride=stride)
        Xs.append(X)
        ys.append(y)
        print(f"{Path(path).name}: {len(y)} windows")
    if not Xs:
        raise FileNotFoundError(f"No CSV files match {pattern}")
    return np.concatenate(Xs), np.concatenate(ys)


if __name__ == "__main__":
    X, y = build_dataset()
    print(f"\nTotal windows: {len(y)}   shape: {X.shape}")
    for i, name in enumerate(CLASSES):
        print(f"  {name:9s}: {int((y == i).sum())}")
