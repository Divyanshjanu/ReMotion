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


class SessionRecorder:
    """Writes frames to data/raw/<exercise>_<date>_<time>.csv."""

    def __init__(self, exercise, out_dir="data/raw"):
        self.exercise = exercise
        self.label = "idle"
        self.frame = 0
        self.start = time.time()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = out / f"{exercise}_{stamp}.csv"
        n = 2
        while self.path.exists():   # never overwrite an earlier recording
            self.path = out / f"{exercise}_{stamp}_{n}.csv"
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
