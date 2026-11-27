"""
ReMotion - level plan driven by the physiotherapist's goal.

The physiotherapist sets a goal knee angle (for example 90 degrees).
The game starts with an easy target near the patient's current ability and
makes it a little deeper every level, until the goal is reached.
A smaller knee angle means a deeper bend.
"""
from dataclasses import dataclass


@dataclass
class LevelPlan:
    start_angle: float = 120.0    # first target: easy
    goal_angle: float = 90.0      # physiotherapist's goal
    step: float = 5.0             # degrees deeper per level
    reps_per_level: int = 3       # good reps on target needed to level up

    level: int = 1
    reps_on_target: int = 0

    @property
    def target(self):
        """Knee angle the patient must reach this level (never deeper than the goal)."""
        return max(self.goal_angle, self.start_angle - (self.level - 1) * self.step)

    @property
    def goal_reached(self):
        return self.target <= self.goal_angle

    @property
    def max_level(self):
        return int((self.start_angle - self.goal_angle) / self.step) + 1

    def record_rep(self, min_knee):
        """
        Count a good rep. Returns True if this rep made the patient level up.
        'min_knee' is the deepest knee angle reached during the rep.
        """
        if min_knee is None or min_knee > self.target:
            return False
        self.reps_on_target += 1
        if self.reps_on_target >= self.reps_per_level and not self.goal_reached:
            self.level += 1
            self.reps_on_target = 0
            return True
        return False
