"""
ReMotion - cut a recorded session (any exercise) into reps, the same way the live
game does (model/reference.py RepSegmenter on the exercise's angle).

The exercise angle is computed from the saved landmark features: they are only
shifted and scaled (hip-centred, divided by shoulder width), which does not change
any angle. Each rep gets the label that was being recorded for most of its frames.
"""
from dataclasses import dataclass

import numpy as np

from model.dataset import CLASSES, load_session
from model.reference import RepSegmenter
from therapy.exercises import get_exercise
from vision.exercise_angles import exercise_angle

ANGLES = 3


@dataclass
class SessionRep:
    sample: np.ndarray      # [30, 102]
    best: float             # best angle of the rep
    label: str              # majority recorded label during the rep
    start: int              # first frame
    end: int                # frame after the last


def rep_label(frame_labels):
    """Most common recorded label in the rep; idle only if nothing else was recorded."""
    counts = np.bincount(frame_labels, minlength=len(CLASSES))
    idle = CLASSES.index("idle")
    if counts.sum() > counts[idle]:
        counts[idle] = 0
    return CLASSES[int(counts.argmax())]


def frame_points(features):
    """One feature row -> {landmark index: 3D point} (missing points left out)."""
    pts = features[ANGLES:].reshape(-1, 3)
    return {i: p for i, p in enumerate(pts) if np.all(np.isfinite(p)) and np.any(p != 0)}


@dataclass
class IgnoredRep:
    best: float | None      # best angle: outside the exercise's plausible range
    label: str
    start: int
    end: int


def session_reps(path, exercise_key, side=None, with_ignored=False):
    """
    All reps in one recording, with their label. with_ignored=True also returns the
    movements the rep cutter threw away (too shallow or a misread pose), so the
    plausibility limits in therapy/exercises.py can be checked against real data.
    """
    exercise = get_exercise(exercise_key)
    features, labels = load_session(path)
    seg = RepSegmenter(exercise)
    reps, ignored, start = [], [], None
    for i, feats in enumerate(features):
        angle = exercise_angle(exercise, frame_points(feats), side)
        if exercise.in_rep(angle) and start is None:
            start = i
        before = seg.ignored
        done = seg.update(feats, angle)
        if not exercise.in_rep(angle):
            if done is not None and start is not None:
                reps.append(SessionRep(done[0], done[1], rep_label(labels[start:i]), start, i))
            elif seg.ignored > before and start is not None:
                ignored.append(IgnoredRep(seg.ignored_peaks[-1], rep_label(labels[start:i]), start, i))
            start = None
    return (reps, ignored) if with_ignored else reps
