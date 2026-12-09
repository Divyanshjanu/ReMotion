"""
ReMotion - session recorder.

Saves one row per video frame to a CSV file: the label you are recording,
the joint angles, and all 33 body landmarks (x, y, z, visibility).
These files become the training data for the 1D-CNN.
"""
import csv
import time
from datetime import datetime
from pathlib import Path

NUM_LANDMARKS = 33
LABELS = {"0": "idle", "1": "correct", "2": "incorrect", "3": "cheat"}

ANGLE_COLUMNS = ["left_knee", "right_knee", "trunk_lean"]
LANDMARK_COLUMNS = [f"lm{i}_{k}" for i in range(NUM_LANDMARKS) for k in ("x", "y", "z", "v")]
COLUMNS = ["frame", "time_s", "exercise", "label"] + ANGLE_COLUMNS + LANDMARK_COLUMNS


def blank(value):
    """Write None as an empty cell so missing values are easy to spot."""
    return "" if value is None else round(float(value), 4)


def person_of(path):
    """
    Person name from a file like squat_mirza_20261128_222545.csv or
    sit_to_stand_aseem_20261130_101010.csv (None if the name has no person).
    """
    from therapy.exercises import EXERCISES        # local import: avoid a cycle
    stem = Path(path).stem
    for key in sorted(EXERCISES, key=len, reverse=True):
        if stem.startswith(key + "_"):
            first = stem[len(key) + 1:].split("_")[0]
            return None if first.isdigit() else first
    return None


def exercise_of(path):
    """Exercise key from a file like arm_raise_mirza_20261203_101010.csv (None if unknown)."""
    from therapy.exercises import EXERCISES
    stem = Path(path).stem
    for key in sorted(EXERCISES, key=len, reverse=True):
        if stem.startswith(key + "_"):
            return key
    return None


class SessionRecorder:
    """Writes frames to data/raw/<exercise>_<person>_<date>_<time>.csv (person is optional)."""

    def __init__(self, exercise, out_dir="data/raw", person=None):
        self.exercise = exercise
        self.label = "idle"
        self.frame = 0
        self.start = time.time()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{exercise}_{person.strip().lower()}" if person else exercise
        self.path = out / f"{name}_{stamp}.csv"
        n = 2
        while self.path.exists():   # never overwrite an earlier recording
            self.path = out / f"{name}_{stamp}_{n}.csv"
            n += 1
        self._file = open(self.path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)

    def set_label(self, key):
        """Change the current label with a key: 0 idle, 1 correct, 2 incorrect, 3 cheat."""
        if key in LABELS:
            self.label = LABELS[key]
            return True
        return False

    def write(self, landmarks, left_knee=None, right_knee=None, trunk=None):
        """
        Save one frame. 'landmarks' is MediaPipe's landmark list, or None if
        no person was found (then the landmark cells are left empty).
        """
        row = [self.frame, round(time.time() - self.start, 3), self.exercise, self.label,
               blank(left_knee), blank(right_knee), blank(trunk)]
        if landmarks is None:
            row += [""] * len(LANDMARK_COLUMNS)
        else:
            for lm in list(landmarks)[:NUM_LANDMARKS]:
                row += [blank(lm.x), blank(lm.y), blank(lm.z), blank(lm.visibility)]
        self._writer.writerow(row)
        self.frame += 1

    def close(self):
        self._file.close()
        return self.path
