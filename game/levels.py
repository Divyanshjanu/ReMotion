"""
ReMotion - level plan driven by the physiotherapist's goal.

The physiotherapist sets a goal angle (for example a 90 degree knee bend, or the
arm raised to 90 degrees). The game starts with an easy target near the patient's
current ability and makes it a little harder every level, until the goal is reached.
For knee exercises a smaller angle is harder (deeper); for raises a larger one is.
"""
from dataclasses import dataclass


@dataclass
class LevelPlan:
    start_angle: float = 120.0    # first target: easy
    goal_angle: float = 90.0      # physiotherapist's goal
    step: float = 5.0             # degrees deeper per level
    reps_per_level: int = 3       # good reps on target needed to level up
    lower_is_better: bool = True  # knee: smaller = deeper; arm / leg raise: larger = higher

    level: int = 1
    reps_on_target: int = 0

    @property
    def target(self):
        """Angle the patient must reach this level (never past the goal)."""
        moved = (self.level - 1) * self.step
        if self.lower_is_better:
            return max(self.goal_angle, self.start_angle - moved)
        return min(self.goal_angle, self.start_angle + moved)

    @property
    def goal_reached(self):
        return self.target <= self.goal_angle if self.lower_is_better else self.target >= self.goal_angle

    @property
    def max_level(self):
        return int(abs(self.start_angle - self.goal_angle) / self.step) + 1

    def reached(self, value):
        """Did a rep with this best angle reach this level's target?"""
        if value is None:
            return False
        return value <= self.target if self.lower_is_better else value >= self.target

    def record_rep(self, best):
        """
        Count a good rep. Returns True if this rep made the patient level up.
        'best' is the best angle of the rep (deepest knee, highest arm).
        """
        if not self.reached(best):
            return False
        self.reps_on_target += 1
        if self.reps_on_target >= self.reps_per_level and not self.goal_reached:
            self.level += 1
            self.reps_on_target = 0
            return True
        return False
