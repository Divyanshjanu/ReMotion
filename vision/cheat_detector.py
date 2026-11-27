"""
ReMotion - rep tracker with a simple cheat detector.

A rep goes: standing ("up") -> squat ("down") -> standing again.
While a rep is in progress we remember the largest trunk lean.
When the rep finishes, it counts as "good" only if the lean stayed under the limit.
"""
from dataclasses import dataclass, field

DOWN_ANGLE = 100       # knee angle below this = bottom of the squat
UP_ANGLE = 160         # knee angle above this = standing again
MAX_TRUNK_LEAN = 20    # degrees of trunk tilt allowed during a rep


@dataclass
class RepTracker:
    down_angle: float = DOWN_ANGLE
    up_angle: float = UP_ANGLE
    max_lean: float = MAX_TRUNK_LEAN

    stage: str = "up"
    good_reps: int = 0
    cheat_reps: int = 0
    worst_lean_this_rep: float = 0.0
    last_result: str = ""          # "good", "cheat" or "" before the first rep
    history: list = field(default_factory=list)

    @property
    def total_reps(self):
        return self.good_reps + self.cheat_reps

    def is_leaning(self, trunk_lean):
        """True if the current trunk lean is over the limit."""
        return trunk_lean is not None and trunk_lean > self.max_lean

    def update(self, knee_angle, trunk_lean=None):
        """
        Feed one frame. Returns "good" or "cheat" on the frame a rep finishes, else None.
        knee_angle: the more bent knee, in degrees.
        trunk_lean: trunk tilt from vertical in degrees, or None if not visible.
        """
        if knee_angle is None:
            return None

        # Track the worst lean while the person is moving through a rep
        if trunk_lean is not None and (self.stage == "down" or knee_angle < self.up_angle):
            self.worst_lean_this_rep = max(self.worst_lean_this_rep, trunk_lean)

        if knee_angle < self.down_angle:
            self.stage = "down"
            return None

        if knee_angle > self.up_angle and self.stage == "down":
            self.stage = "up"
            result = "cheat" if self.worst_lean_this_rep > self.max_lean else "good"
            if result == "good":
                self.good_reps += 1
            else:
                self.cheat_reps += 1
            self.history.append({"result": result,
                                 "worst_lean": round(self.worst_lean_this_rep, 1)})
            self.last_result = result
            self.worst_lean_this_rep = 0.0
            return result

        # Standing still between reps: reset the lean tracker
        if knee_angle > self.up_angle:
            self.worst_lean_this_rep = 0.0
        return None
