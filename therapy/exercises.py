"""
ReMotion - exercise library.

Every exercise the physiotherapist can prescribe is described here once:
which joint angle is measured, which way is "better", sensible start/goal
angles, and what correct / incorrect / cheat look like.

'ready' says whether a trained model exists for it. Only squats are ready now;
the others are planned (they need recordings first, then one training run each).
Adding an exercise = record it, train its model, set ready=True here.
"""
from dataclasses import dataclass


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
    ready: bool = False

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
        cheat="chest leans far forward", ready=True),
    "sit_to_stand": Exercise(
        key="sit_to_stand", name="Sit to stand", body_part="knee and hip", angle="knee",
        lower_is_better=False, default_start=150, default_goal=170, one_side=False,
        correct="stand up fully without the hands", incorrect="only half way up or dropping back",
        cheat="pushing up with the hands"),
    "side_leg_raise": Exercise(
        key="side_leg_raise", name="Side leg raise", body_part="hip", angle="hip abduction",
        lower_is_better=False, default_start=15, default_goal=35, one_side=True,
        correct="straight leg out to the side, body upright", incorrect="leg barely lifts or bends",
        cheat="leaning the body to the other side"),
    "arm_raise": Exercise(
        key="arm_raise", name="Arm raise to the side", body_part="shoulder",
        angle="shoulder abduction", lower_is_better=False, default_start=45, default_goal=90,
        one_side=True, correct="straight arm out to the side, slowly",
        incorrect="only half way up or bent elbow", cheat="leaning sideways or shrugging"),
}


def get_exercise(key):
    try:
        return EXERCISES[key]
    except KeyError:
        raise ValueError(f"Unknown exercise '{key}'. Choose from: {', '.join(EXERCISES)}") from None
