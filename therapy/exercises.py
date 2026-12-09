"""
ReMotion - exercise library.

Every exercise the physiotherapist can prescribe is described here once:
which joint angle is measured, which way is "better", sensible start/goal
angles, and what correct / incorrect / cheat look like.

Every exercise works with a physio reference (experiments/record_reference.py):
the physio records 3 correct reps for the patient, and each later rep is compared
with them by the rep encoder (model/embedding.py). No training per exercise.
'rep_threshold' is where a rep starts: the angle has left the resting position.
Squats also work without a reference (the 1D-CNN trained on our recordings).
"""
from dataclasses import dataclass

from vision.angles import MIN_REAL_KNEE_ANGLE


@dataclass(frozen=True)
class Exercise:
    key: str
    name: str
    body_part: str
    angle: str               # joint angle the game tracks
    lower_is_better: bool    # True: bending deeper = smaller angle (knee). False: raising higher
    default_start: float     # easy first target (degrees)
    default_goal: float      # typical physio goal (degrees)
    one_side: bool           # done one side at a time (left / right)
    correct: str
    incorrect: str
    cheat: str
    rep_threshold: float     # a rep is in progress while the angle is past this value
    min_peak: float = None   # a rep must at least reach this (else it was noise, not a rep)
    max_peak: float = None   # ... and cannot go past this (else the pose was misread)
    ready: bool = True
    has_cnn: bool = False    # a trained 1D-CNN exists (squat only)
    best_label: str = ""     # dashboard name of a rep's best angle, e.g. "Deepest knee bend"
    better_note: str = ""    # how to read that number, e.g. "lower is deeper"
    short_angle: str = ""    # short name for the symmetry label, e.g. "knee"

    def in_rep(self, value):
        """Has the body moved far enough from rest to be inside a rep?"""
        if value is None:
            return False
        return value < self.rep_threshold if self.lower_is_better else value > self.rep_threshold

    def plausible(self, best):
        """Is this best angle a real rep, not tracking noise or a misread pose?"""
        if best is None:
            return False
        lo, hi = sorted(v for v in (self.min_peak, self.max_peak))
        return lo <= best <= hi

    def better(self, values):
        """Best value of a rep in this exercise's direction (deepest knee, highest arm)."""
        known = [v for v in values if v is not None]
        if not known:
            return None
        return min(known) if self.lower_is_better else max(known)

    def reached(self, value, target):
        """Did this rep reach the target angle?"""
        if value is None:
            return False
        return value <= target if self.lower_is_better else value >= target

    def valid_range(self, start, goal):
        """The goal must be harder than the start, in this exercise's direction."""
        return goal < start if self.lower_is_better else goal > start


EXERCISES = {
    "squat": Exercise(
        key="squat", name="Squat", body_part="knee and hip", angle="knee",
        lower_is_better=True, default_start=120, default_goal=90, one_side=False,
        correct="slow and deep, back straight", incorrect="only half way down or too fast",
        cheat="chest leans far forward", rep_threshold=160, min_peak=155, max_peak=MIN_REAL_KNEE_ANGLE, has_cnn=True,
        best_label="Deepest knee bend", better_note="lower is deeper", short_angle="knee"),
    "sit_to_stand": Exercise(
        key="sit_to_stand", name="Sit to stand", body_part="knee and hip", angle="knee",
        lower_is_better=False, default_start=150, default_goal=170, one_side=False,
        correct="stand up fully without the hands", incorrect="only half way up or dropping back",
        cheat="pushing up with the hands", rep_threshold=120,
        min_peak=140, max_peak=185,
        best_label="Straightest knee when standing", better_note="higher is straighter", short_angle="knee"),
    "side_leg_raise": Exercise(
        key="side_leg_raise", name="Side leg raise", body_part="hip", angle="hip abduction",
        lower_is_better=False, default_start=15, default_goal=35, one_side=True,
        correct="straight leg out to the side, body upright", incorrect="leg barely lifts or bends",
        cheat="leaning the body to the other side", rep_threshold=12,
        min_peak=16, max_peak=70,
        best_label="Highest leg raise", better_note="higher is better", short_angle="hip"),
    "arm_raise": Exercise(
        key="arm_raise", name="Arm raise to the side", body_part="shoulder",
        angle="shoulder abduction", lower_is_better=False, default_start=45, default_goal=90,
        one_side=True, correct="straight arm out to the side, slowly",
        incorrect="only half way up or bent elbow", cheat="leaning sideways or shrugging",
        rep_threshold=30, min_peak=40, max_peak=150,
        best_label="Highest arm raise", better_note="higher is better", short_angle="shoulder"),
}


def get_exercise(key):
    try:
        return EXERCISES[key]
    except KeyError:
        raise ValueError(f"Unknown exercise '{key}'. Choose from: {', '.join(EXERCISES)}") from None
