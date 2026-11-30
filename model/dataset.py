"""
ReMotion - turn recorded CSV sessions into training windows for the 1D-CNN.

Each frame becomes a feature vector:
  - 3 angles (left knee, right knee, trunk lean), scaled to 0..1
  - 33 landmarks (x, y, z), centred on the hips and scaled by shoulder width,
    so it does not matter where you stand or how tall you are
  - landmark values are clipped to +-FEATURE_CLIP: one glitchy frame with a tiny
    shoulder width could otherwise produce values in the hundreds, which ruins
    int8 quantization for the Coral (all normal values would round to zero)

Frames are then cut into overlapping windows (default 30 frames = about 1 second
at 30 FPS). Each window gets the label that most of its frames have.
"""
import csv
import glob
import warnings
from pathlib import Path

import numpy as np

from model.recorder import ANGLE_COLUMNS, NUM_LANDMARKS

CLASSES = ["idle", "correct", "incorrect", "cheat"]
LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER = 23, 24, 11, 12
NUM_FEATURES = len(ANGLE_COLUMNS) + NUM_LANDMARKS * 3
FEATURE_CLIP = 6.0           # body points stay within about 6 shoulder widths of the hips
MIN_SHOULDER_WIDTH = 0.02    # smaller means the shoulders were not seen properly


def to_float(cell):
    """CSV cell -> float, or NaN if it is empty."""
    return float(cell) if cell != "" else np.nan


def frame_features(row):
    """One CSV row -> feature vector of length NUM_FEATURES (NaN where unknown)."""
    angles = np.array([to_float(row[c]) for c in ANGLE_COLUMNS]) / 180.0

    pts = np.array([[to_float(row[f"lm{i}_{k}"]) for k in ("x", "y", "z")]
                    for i in range(NUM_LANDMARKS)])
    return np.concatenate([angles, landmark_features(pts)])


def landmark_features(pts):
    """33 x 3 points -> 99 values: centred on the hips, scaled by shoulder width, clipped."""
    hip_centre = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2
    shoulder_width = np.linalg.norm(pts[LEFT_SHOULDER, :2] - pts[RIGHT_SHOULDER, :2])
    if not np.isfinite(shoulder_width) or shoulder_width < MIN_SHOULDER_WIDTH:
        return np.full(pts.size, np.nan)
    return np.clip((pts - hip_centre) / shoulder_width, -FEATURE_CLIP, FEATURE_CLIP).ravel()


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


def build_dataset(pattern="data/raw/squat_*.csv", window=30, stride=5):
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




# ---------------------------------------------------------------------------
# Rep-based samples: one sample per rep instead of fixed-position windows.
# A fixed window often catches only the top half of a full squat, which looks
# exactly like a half squat. Cutting at the real start and end of each rep
# means every sample contains the whole movement, including the bottom.
# ---------------------------------------------------------------------------

REP_START_ANGLE = 160   # a rep starts when the knee bends below this
REP_MIN_FRAMES = 8      # shorter dips are just noise
REP_SIZE = 30           # every rep is resampled to this many frames


def knee_curve(features):
    """Smaller of the two knee angles per frame, in degrees. NaN where unknown (0)."""
    knees = features[:, :2] * 180.0
    knees[knees <= 1.0] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # frames with no visible knee
        return np.nanmin(knees, axis=1)


def resample(segment, size=REP_SIZE):
    """Stretch or squeeze a [frames, features] segment to exactly 'size' frames."""
    src = np.linspace(0, len(segment) - 1, size)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, len(segment) - 1)
    frac = (src - lo)[:, None]
    return segment[lo] * (1 - frac) + segment[hi] * frac


def find_reps(knee, start_angle=REP_START_ANGLE, min_frames=REP_MIN_FRAMES):
    """Return (start, end) frame ranges where the knee stays bent below start_angle."""
    reps, begin = [], None
    for t, angle in enumerate(knee):
        bent = np.isfinite(angle) and angle < start_angle
        if bent and begin is None:
            begin = t
        elif not bent and begin is not None:
            if t - begin >= min_frames:
                reps.append((begin, t))
            begin = None
    if begin is not None and len(knee) - begin >= min_frames:
        reps.append((begin, len(knee)))
    return reps


def make_rep_samples(features, labels, size=REP_SIZE, idle_stride=15):
    """
    One sample per detected rep (label = most common label inside the rep),
    plus idle samples taken from standing periods between reps.
    """
    knee = knee_curve(features)
    X, y = [], []
    in_rep = np.zeros(len(features), dtype=bool)

    for start, end in find_reps(knee):
        in_rep[start:end] = True
        X.append(resample(features[start:end], size))
        y.append(int(np.bincount(labels[start:end], minlength=len(CLASSES)).argmax()))

    idle = CLASSES.index("idle")
    for start in range(0, len(features) - size + 1, idle_stride):
        chunk = slice(start, start + size)
        if not in_rep[chunk].any() and (labels[chunk] == idle).all():
            X.append(features[chunk])
            y.append(idle)

    if not X:
        return np.empty((0, size, NUM_FEATURES), dtype=np.float32), np.empty(0, dtype=int)
    return np.stack(X).astype(np.float32), np.array(y)


if __name__ == "__main__":
    total = np.zeros(len(CLASSES), dtype=int)
    for path in sorted(glob.glob("data/raw/squat_*.csv")):
        _, y = make_rep_samples(*load_session(path))
        counts = np.bincount(y, minlength=len(CLASSES))
        total += counts
        print(f"{Path(path).name}: " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, counts)))
    print("\nTotal samples: " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, total)))
