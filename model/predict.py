"""
ReMotion - live rep classification with the trained 1D-CNN.

Feed one frame at a time. The classifier watches the knee angle, collects the
frames of each rep, and when the rep ends it resamples the rep to 30 frames
(exactly like model/dataset.py does for training) and asks the model:
idle, correct, incorrect or cheat?
"""
import json
from pathlib import Path

import numpy as np

from model.dataset import (ANGLE_COLUMNS, CLASSES, NUM_LANDMARKS, REP_MIN_FRAMES,
                           REP_START_ANGLE, frame_features, resample)

MODEL_PATH = Path("model/saved_models/remotion_1dcnn.keras")


def live_features(landmarks, left_knee, right_knee, trunk):
    """
    Build the same feature vector that training used, from live values.
    Goes through frame_features() so live and training preprocessing can never differ.
    """
    row = dict(zip(ANGLE_COLUMNS, ("" if v is None else v for v in (left_knee, right_knee, trunk))))
    for i in range(NUM_LANDMARKS):
        lm = landmarks[i]
        row[f"lm{i}_x"], row[f"lm{i}_y"], row[f"lm{i}_z"] = lm.x, lm.y, lm.z
    return frame_features(row)


class RepClassifier:
    """Detects reps from the knee angle and classifies each finished rep."""

    def __init__(self, model=None, model_path=MODEL_PATH):
        if model is None:
            import tensorflow as tf   # imported here so tests can pass a fake model
            if not Path(model_path).exists():
                raise FileNotFoundError(
                    f"No trained model at {model_path}. Run: python -m model.train_1dcnn")
            model = tf.keras.models.load_model(model_path)
        self.model = model
        self.frames = []          # features of the rep in progress
        self.last_good = None     # last feature vector, to fill gaps
        self.results = []         # (label, confidence) for every finished rep

    def update(self, features, knee_angle):
        """
        Feed one frame. Returns (label, confidence) when a rep has just finished,
        otherwise None.
        """
        features = np.asarray(features, dtype=float)
        if self.last_good is not None:
            missing = np.isnan(features)
            features[missing] = self.last_good[missing]
        features = np.nan_to_num(features, nan=0.0)
        self.last_good = features

        bent = knee_angle is not None and knee_angle < REP_START_ANGLE
        if bent:
            self.frames.append(features)
            return None

        if len(self.frames) >= REP_MIN_FRAMES:
            rep = resample(np.stack(self.frames))[None].astype(np.float32)
            probs = np.asarray(self.model(rep, training=False))[0]
            result = (CLASSES[int(probs.argmax())], float(probs.max()))
            self.results.append(result)
            self.frames = []
            return result

        self.frames = []          # too short to be a rep
        return None

    def summary(self):
        """Count of each label over the session."""
        return {c: sum(1 for label, _ in self.results if label == c) for c in CLASSES}


def load_model_info(path=MODEL_PATH.with_suffix(".json")):
    """Accuracy and settings saved next to the model by the trainer."""
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}
