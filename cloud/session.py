"""
ReMotion - session summary.

Collects one entry per rep during a game, then builds a small summary
for the physiotherapist. Only numbers are stored, never video.
"""
from datetime import datetime

from vision.angles import symmetry_index


class SessionLog:
    def __init__(self, exercise="squat", patient="demo", lower_is_better=None):
        self.exercise = exercise
        if lower_is_better is None:
            from therapy.exercises import EXERCISES
            lower_is_better = EXERCISES[exercise].lower_is_better if exercise in EXERCISES else True
        self.lower_is_better = lower_is_better
        self.patient = patient
        self.started = datetime.now()
        self.reps = []

    def add_rep(self, label, confidence, min_left=None, min_right=None, max_trunk=None,
                best=None, distance=None, part=None):
        """
        Store one judged rep: deepest left/right knee, worst lean, and for any exercise
        its best angle ('best'), distance to the physio's reference and the body part to fix.
        """
        self.reps.append({
            "best": None if best is None else round(float(best), 1),
            "distance": None if distance is None else round(float(distance), 3),
            "part": part,
            "label": label,
            "confidence": round(float(confidence), 3),
            "min_left": None if min_left is None else round(float(min_left), 1),
            "min_right": None if min_right is None else round(float(min_right), 1),
            "max_trunk": None if max_trunk is None else round(float(max_trunk), 1),
        })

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
        sym = [symmetry_index(r["min_left"], r["min_right"]) for r in good
               if r["min_left"] is not None and r["min_right"] is not None]

        return {
            "patient": self.patient,
            "exercise": self.exercise,
            "date": self.started.strftime("%Y-%m-%d %H:%M"),
            "duration_s": round((datetime.now() - self.started).total_seconds()),
            "reps_total": len(counted),
            "reps_correct": len(good),
            "reps_incorrect": sum(r["label"] == "incorrect" for r in counted),
            "reps_cheat": sum(r["label"] == "cheat" for r in counted),
            "reps_form": sum(r["label"] == "form" for r in counted),
            "best_depth": pick(depths) if depths else None,
            "avg_depth": round(sum(depths) / len(depths), 1) if depths else None,
            "avg_symmetry_gap": round(sum(sym) / len(sym), 1) if sym else None,
            "level": level,
            "steps": steps,
            "goal_angle": goal_angle,
            "reps": self.reps,
        }
