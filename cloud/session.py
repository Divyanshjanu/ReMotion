"""
ReMotion - session summary.

Collects one entry per rep during a game, then builds a small summary
for the physiotherapist. Only numbers are stored, never video.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from vision.angles import symmetry_index


def exercise_labels(exercise_key):
    """What the dashboard calls this exercise's numbers (falls back to generic words)."""
    from therapy.exercises import EXERCISES
    ex = EXERCISES.get(exercise_key)
    if ex is None:
        return {"name": exercise_key, "angle": "angle", "short_angle": "joint",
                "best_label": "Best angle", "better_note": "", "lower_is_better": True, "one_side": False}
    return {"name": ex.name, "angle": ex.angle, "short_angle": ex.short_angle or ex.angle,
            "best_label": ex.best_label or f"Best {ex.angle} angle", "better_note": ex.better_note,
            "lower_is_better": ex.lower_is_better, "one_side": ex.one_side}


def now():
    """Clock time for session dates. REMOTION_TZ (e.g. America/Toronto) is set in the
    Docker image, because Azure containers run on UTC. The Pi uses its own clock."""
    tz = os.getenv("REMOTION_TZ")
    return datetime.now(ZoneInfo(tz)) if tz else datetime.now()


class SessionLog:
    def __init__(self, exercise="squat", patient="demo", lower_is_better=None, side=None):
        self.exercise = exercise
        if lower_is_better is None:
            from therapy.exercises import EXERCISES
            lower_is_better = EXERCISES[exercise].lower_is_better if exercise in EXERCISES else True
        self.lower_is_better = lower_is_better
        self.side = side if side in ("left", "right") else "both"
        self.patient = patient
        self.started = now()
        self.reps = []

    def add_rep(self, label, confidence, min_left=None, min_right=None, max_trunk=None,
                best=None, distance=None, part=None, best_left=None, best_right=None):
        """
        Store one judged rep: deepest left/right knee, worst lean, and for any exercise
        its best angle ('best'), distance to the physio's reference, the body part to fix,
        and the best angle of the exercise's own joint on each side (for symmetry).
        """
        self.reps.append({
            "best_left": None if best_left is None else round(float(best_left), 1),
            "best_right": None if best_right is None else round(float(best_right), 1),
            "best": None if best is None else round(float(best), 1),
            "distance": None if distance is None else round(float(distance), 3),
            "part": part,
            "label": label,
            "confidence": round(float(confidence), 3),
            "min_left": None if min_left is None else round(float(min_left), 1),
            "min_right": None if min_right is None else round(float(min_right), 1),
            "max_trunk": None if max_trunk is None else round(float(max_trunk), 1),
        })

    def rep_symmetry(self, rep):
        """
        Symmetry index of one rep on the exercise's own joint (knee for squats, shoulder
        for arm raises, hip for side leg raises). Only when BOTH sides did the movement:
        an arm raise done with one arm has no left/right pair inside the rep (compare
        the left and right sessions instead, the dashboard does that).
        """
        from therapy.exercises import EXERCISES
        ex = EXERCISES.get(self.exercise)
        left, right = rep.get("best_left"), rep.get("best_right")
        if left is None and right is None and (ex is None or ex.angle == "knee"):
            left, right = rep.get("min_left"), rep.get("min_right")      # older sessions: knees
        if left is None or right is None:
            return None
        if ex is not None and not (ex.in_rep(left) and ex.in_rep(right)):
            return None                                                 # one side stayed at rest
        return symmetry_index(left, right)

    def summary(self, level=None, steps=None, goal_angle=None):
        """Numbers the physiotherapist cares about, for this session."""
        counted = [r for r in self.reps if r["label"] != "idle"]
        good = [r for r in counted if r["label"] == "correct"]

        def deepest(rep):
            if rep.get("best") is not None:
                return rep["best"]
            sides = [v for v in (rep["min_left"], rep["min_right"]) if v is not None]
            return min(sides) if sides else None

        pick = min if self.lower_is_better else max

        depths = [d for d in (deepest(r) for r in good) if d is not None]
        sym = [g for g in (self.rep_symmetry(r) for r in good) if g is not None]
        labels = exercise_labels(self.exercise)

        return {
            "patient": self.patient,
            "exercise": self.exercise,
            "date": self.started.strftime("%Y-%m-%d %H:%M"),
            "duration_s": round((now() - self.started).total_seconds()),
            "reps_total": len(counted),
            "reps_correct": len(good),
            "reps_incorrect": sum(r["label"] == "incorrect" for r in counted),
            "reps_cheat": sum(r["label"] == "cheat" for r in counted),
            "reps_form": sum(r["label"] == "form" for r in counted),
            "best_depth": pick(depths) if depths else None,
            "avg_depth": round(sum(depths) / len(depths), 1) if depths else None,
            "avg_symmetry_gap": round(sum(sym) / len(sym), 1) if sym else None,
            "symmetry_reps": len(sym),                 # good reps where both sides moved
            "symmetry_joint": labels["short_angle"],
            "side": self.side,
            "angle": labels["angle"],
            "best_label": labels["best_label"],
            "better_note": labels["better_note"],
            "lower_is_better": self.lower_is_better,
            "level": level,
            "steps": steps,
            "goal_angle": goal_angle,
            "reps": self.reps,
        }
