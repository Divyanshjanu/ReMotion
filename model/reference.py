"""
ReMotion - the physio's reference reps, and judging new reps against them.

1. In the clinic the physio has the patient do a few correct reps
   (experiments/record_reference.py). They are saved per patient and exercise:
       data/references/<patient>/<exercise>.npz
2. At home every rep is turned into an embedding by the rep encoder and compared
   with the reference reps. Far from all of them = form is off. The body part that
   differs most from the closest reference rep is named, so the coach can say
   "check your trunk" instead of just "wrong".

Rep detection works for any exercise: a rep is the time the exercise's angle is
past its rep_threshold (therapy/exercises.py), e.g. knee below 160 deg for a squat
or arm above 30 deg for an arm raise.
"""
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from model.dataset import REP_MIN_FRAMES, resample
from model.embedding import nearest_distance

REF_DIR = Path("data/references")
N_ANGLES = 3

# Body parts as MediaPipe landmark indices (left/right = the patient's own side)
BODY_PARTS = {
    "trunk": [11, 12, 23, 24],
    "head": [0, 7, 8],
    "left arm": [13, 15, 17, 19, 21],
    "right arm": [14, 16, 18, 20, 22],
    "left leg": [25, 27, 29, 31],
    "right leg": [26, 28, 30, 32],
}


def _slug(text):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text.strip().lower())


def reference_path(patient, exercise, folder=None):
    return Path(folder or REF_DIR) / _slug(patient) / f"{_slug(exercise)}.npz"


@dataclass
class Reference:
    patient: str
    exercise: str
    reps: np.ndarray                    # [k, 30, 102] resampled reference reps
    peaks: list                         # best angle of every reference rep
    side: str | None = None
    created: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))

    def save(self, folder=None):
        path = reference_path(self.patient, self.exercise, folder)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, reps=self.reps.astype(np.float32))
        path.with_suffix(".json").write_text(json.dumps(
            {"patient": self.patient, "exercise": self.exercise, "peaks": self.peaks,
             "side": self.side, "created": self.created, "reps": int(len(self.reps))}, indent=2))
        return path


def load_reference(patient, exercise, folder=None):
    """The saved Reference, or None if the physio has not recorded one yet."""
    path = reference_path(patient, exercise, folder)
    if not path.exists():
        return None
    info = json.loads(path.with_suffix(".json").read_text())
    return Reference(patient=info["patient"], exercise=info["exercise"],
                     reps=np.load(path)["reps"], peaks=info["peaks"],
                     side=info.get("side"), created=info["created"])


class RepSegmenter:
    """Collects the frames of each rep from the exercise's angle; works for any exercise."""

    def __init__(self, exercise, min_frames=REP_MIN_FRAMES):
        self.exercise = exercise
        self.min_frames = min_frames
        self.frames, self.angles = [], []
        self.last_good = None
        self.ignored = 0
        self.ignored_peaks = []       # best angle of every rep thrown away (to check the limits)

    def reset(self):
        """Forget the rep in progress (countdown, rest between sets): it can never end as a rep."""
        self.frames, self.angles = [], []

    def update(self, features, angle):
        """Feed one frame. Returns (rep [30, 102], best angle) when a rep has just ended."""
        features = np.asarray(features, dtype=float).copy()
        if self.last_good is not None:
            missing = np.isnan(features)
            features[missing] = self.last_good[missing]
        features = np.nan_to_num(features, nan=0.0)
        self.last_good = features

        if self.exercise.in_rep(angle):
            self.frames.append(features)
            self.angles.append(angle)
            return None
        done = None
        if len(self.frames) >= self.min_frames:
            best = self._best()
            if self.exercise.plausible(best):
                done = (resample(np.stack(self.frames)).astype(np.float32), best)
            else:
                self.ignored += 1             # noise or a misread pose, not a rep
                self.ignored_peaks.append(best)
        self.frames, self.angles = [], []
        return done

    def _best(self):
        """Robust best angle: 10th / 90th percentile, so one glitchy frame cannot fake it."""
        values = np.array([a for a in self.angles if a is not None], dtype=float)
        if values.size == 0:
            return None
        return float(np.percentile(values, 10 if self.exercise.lower_is_better else 90))


def consistent(peaks, tolerance=25.0):
    """
    Index of a reference rep that is far from the others (|peak - median| > tolerance),
    or None if they agree. The physio's reference reps should all look alike.
    """
    if len(peaks) < 3:
        return None
    gaps = np.abs(np.asarray(peaks, dtype=float) - np.median(peaks))
    worst = int(np.argmax(gaps))
    return worst if gaps[worst] > tolerance else None


# ---------- explicit cheat checks ----------
LEAN_LIMIT = 20.0      # deg: forward trunk lean that is always a cheat (if the reference was upright)
TWIST_LIMIT = 25.0     # deg: shoulder line turned away from square
CHEAT_MARGIN = 15.0    # deg allowed above what the physio's own reference reps showed
L_SH, R_SH = 11, 12
TWIST_BASELINE_FRAMES = 3   # a rep's own starting twist = median of its first frames


def rep_lean(rep):
    """Calibrated trunk lean per frame of a rep (feature column 2), in degrees."""
    return np.asarray(rep)[:, 2] * 180.0


def rep_twist(rep):
    """Shoulder twist per frame from the landmark features (same formula as vision/pose3d)."""
    lms = np.asarray(rep)[:, N_ANGLES:].reshape(len(rep), -1, 3)
    d = lms[:, L_SH] - lms[:, R_SH]
    return np.degrees(np.arctan2(d[:, 2], d[:, 0]))


def rep_twist_change(rep, baseline_frames=TWIST_BASELINE_FRAMES):
    """
    How far the shoulders turn during the rep, per frame: twist minus the rep's own
    starting twist, wrapped into [-180, 180). Standing at another angle to the camera
    (home vs clinic) shifts every frame by the same amount and so cancels out.
    """
    from vision.pose3d import wrap_deg
    twist = rep_twist(rep)
    start = np.median(twist[:baseline_frames])
    return wrap_deg(twist - start)


class CheatCheck:
    """
    Explicit cheat rules, judged on the rep's features so the live rep and the
    reference are measured the same way:
      lean   90th-percentile trunk lean > max(20 deg, reference + 15 deg)
      twist  90th-percentile turn of the shoulders during the rep, measured from the
             rep's own starting twist (wrapped angle difference)
             > max(25 deg, reference + 15 deg)
    Limits follow the reference, so exercises that need some lean (a deep squat)
    are not flagged for the lean the physio accepted.
    """

    def __init__(self, reference_reps):
        ref = np.asarray(reference_reps)
        lean = np.concatenate([rep_lean(r) for r in ref])
        turn = np.concatenate([np.abs(rep_twist_change(r)) for r in ref])
        self.lean_limit = max(LEAN_LIMIT, float(np.percentile(lean, 90)) + CHEAT_MARGIN)
        self.twist_limit = max(TWIST_LIMIT, float(np.percentile(turn, 90)) + CHEAT_MARGIN)

    def check(self, rep):
        """(reason, part) if the rep cheats, else (None, None)."""
        lean = float(np.percentile(rep_lean(rep), 90))
        if lean > self.lean_limit:
            return f"Don't lean forward ({lean:.0f} deg)", "trunk"
        twist = float(np.percentile(np.abs(rep_twist_change(rep)), 90))
        if twist > self.twist_limit:
            return f"Don't twist your shoulders ({twist:.0f} deg)", "shoulders"
        return None, None


def worst_part(rep, reference_rep):
    """Body part whose landmarks are furthest from the reference rep, on average over the rep."""
    a = rep[:, N_ANGLES:].reshape(len(rep), -1, 3)
    b = reference_rep[:, N_ANGLES:].reshape(len(reference_rep), -1, 3)
    gap = np.linalg.norm(a - b, axis=2).mean(axis=0)        # per landmark
    scores = {part: float(gap[idx].mean()) for part, idx in BODY_PARTS.items()}
    return max(scores, key=scores.get)


@dataclass
class Verdict:
    form_ok: bool
    distance: float
    threshold: float
    part: str | None          # body part that differs most (only when form is off)


class RepJudge:
    """Compares a rep with the patient's reference reps using the rep encoder."""

    def __init__(self, reference, encoder, threshold=None, strictness=1.0):
        self.reference = reference
        self.encoder = encoder
        self.ref_z = encoder(reference.reps)
        base = threshold if threshold is not None else getattr(encoder, "threshold", 0.5)
        self.threshold = base / max(strictness, 1e-6)     # stricter = smaller allowed distance
        self.cheat = CheatCheck(reference.reps)

    def judge(self, rep):
        z = self.encoder(rep[None])
        distance = float(nearest_distance(z, self.ref_z)[0])
        ok = distance <= self.threshold
        part = None
        if not ok:
            closest = int(np.argmin(np.linalg.norm(self.ref_z - z, axis=1)))
            part = worst_part(rep, self.reference.reps[closest])
        return Verdict(ok, distance, self.threshold, part)
