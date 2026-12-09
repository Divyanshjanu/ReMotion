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


TFLITE_PATH = MODEL_PATH.parent / "remotion_1dcnn_float.tflite"   # made by model/export_tflite.py


class ModelUnavailable(RuntimeError):
    """No usable 1D-CNN on this machine (friendly message for the user)."""


def load_classifier(model_path=None, tflite_path=None):
    """
    The trained 1D-CNN: the Keras model when TensorFlow is installed (Mac), otherwise
    its float TFLite copy (Raspberry Pi, ai-edge-litert only). Same answers either way
    (tests/test_tflite.py checks that).
    """
    model_path = Path(model_path or MODEL_PATH)
    tflite_path = Path(tflite_path or TFLITE_PATH)
    try:
        import tensorflow as tf
    except ImportError:
        tf = None
    if tf is not None and Path(model_path).exists():
        return tf.keras.models.load_model(model_path)
    if Path(tflite_path).exists():
        from model.tflite_model import TFLiteModel
        return TFLiteModel(tflite_path)
    raise ModelUnavailable(
        f"No 1D-CNN usable here: need {model_path} with TensorFlow, or {tflite_path} "
        "(make it on the Mac with python -m model.export_tflite and copy it over). "
        "Or record a physio reference for this patient: python -m experiments.record_reference")


class RepClassifier:
    """Detects reps from the knee angle and classifies each finished rep."""

    def __init__(self, model=None, model_path=None):
        self.model = model if model is not None else load_classifier(model_path)
        self.frames = []          # features of the rep in progress
        self.last_good = None     # last feature vector, to fill gaps
        self.results = []         # (label, confidence) for every finished rep

    def reset(self):
        """Forget the rep in progress (countdown, rest between sets)."""
        self.frames = []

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
