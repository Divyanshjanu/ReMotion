"""
ReMotion - patient plan written by the physiotherapist.

The physio picks exercises from the library (therapy/exercises.py) and sets,
for each one: sets x reps, start and goal angle, and which side. ReMotion does
not decide what is medically right; it follows the physio's plan and reports back.

Plans are small JSON files in data/plans/<patient>.json.

Make a plan from the terminal (the dashboard can do this too):
    python -m therapy.plan new ravi --injured-side left --add squat:2x10:120-90
    python -m therapy.plan show ravi
"""
import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from therapy.exercises import EXERCISES, get_exercise

PLANS_DIR = Path("data/plans")
SIDES = ("both", "left", "right")


@dataclass
class PlanItem:
    exercise: str
    sets: int = 2
    reps: int = 10
    start: float | None = None      # None = the exercise's default
    goal: float | None = None
    side: str = "both"
    rest_s: int = 30

    def __post_init__(self):
        ex = get_exercise(self.exercise)
        self.start = float(ex.default_start if self.start is None else self.start)
        self.goal = float(ex.default_goal if self.goal is None else self.goal)
        if not 1 <= self.sets <= 10 or not 1 <= self.reps <= 50:
            raise ValueError("sets must be 1-10 and reps 1-50")
        if self.side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}")
        if not ex.valid_range(self.start, self.goal):
            better = "smaller" if ex.lower_is_better else "larger"
            raise ValueError(f"{ex.name}: the goal angle must be {better} than the start angle")

    @property
    def info(self):
        return get_exercise(self.exercise)


@dataclass
class PatientPlan:
    patient: str
    items: list = field(default_factory=list)
    injured_side: str = "none"
    notes: str = ""
    created: str = field(default_factory=lambda: date.today().isoformat())

    def ready_items(self):
        """Exercises the game can run now (a trained model exists)."""
        return [i for i in self.items if i.info.ready]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        items = [PlanItem(**i) for i in d.get("items", [])]
        return cls(patient=d["patient"], items=items, injured_side=d.get("injured_side", "none"),
                   notes=d.get("notes", ""), created=d.get("created", date.today().isoformat()))


def plan_path(patient, folder=PLANS_DIR):
    safe = re.sub(r"[^a-z0-9_-]", "_", patient.strip().lower())
    return Path(folder) / f"{safe}.json"


def save_plan(plan, folder=PLANS_DIR):
    path = plan_path(plan.patient, folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.to_dict(), indent=2))
    return path


def load_plan(patient_or_path, folder=PLANS_DIR):
    path = Path(patient_or_path)
    if not path.suffix:
        path = plan_path(str(patient_or_path), folder)
    if not path.exists():
        raise FileNotFoundError(f"No plan at {path}. Make one: python -m therapy.plan new <patient> ...")
    return PatientPlan.from_dict(json.loads(path.read_text()))


def list_plans(folder=PLANS_DIR):
    """All saved plans, sorted by patient name (broken files are skipped)."""
    plans = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            plans.append(PatientPlan.from_dict(json.loads(path.read_text())))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return plans


def goal_progress(item, best):
    """How far from start to goal a measured angle is, in percent (0-100), or None."""
    if best is None:
        return None
    span = item.start - item.goal if item.info.lower_is_better else item.goal - item.start
    done = item.start - best if item.info.lower_is_better else best - item.start
    return round(max(0.0, min(100.0, 100 * done / span)))


def parse_item(text):
    """'squat:2x10:120-90' or 'arm_raise:3x8:45-90:left' -> PlanItem."""
    parts = text.split(":")
    sets, reps = (int(v) for v in parts[1].lower().split("x")) if len(parts) > 1 else (2, 10)
    start = goal = None
    if len(parts) > 2 and parts[2]:
        start, goal = (float(v) for v in parts[2].split("-"))
    side = parts[3] if len(parts) > 3 else "both"
    return PlanItem(parts[0], sets=sets, reps=reps, start=start, goal=goal, side=side)


class PlanProgress:
    """
    Walks through a plan during a game: exercise by exercise, set by set.
    Only correct reps count. Returns what just happened so the game can react.
    """

    def __init__(self, items):
        if not items:
            raise ValueError("The plan has no exercise the game can run yet.")
        self.items, self.index, self.set_no, self.reps_done = items, 0, 1, 0

    @property
    def item(self):
        return self.items[self.index]

    @property
    def finished(self):
        return self.index >= len(self.items)

    def on_correct_rep(self):
        """Returns 'rep', 'set_done', 'exercise_done' or 'plan_done'."""
        self.reps_done += 1
        if self.reps_done < self.item.reps:
            return "rep"
        self.reps_done = 0
        if self.set_no < self.item.sets:
            self.set_no += 1
            return "set_done"
        self.set_no = 1
        self.index += 1
        return "plan_done" if self.finished else "exercise_done"

    def status(self):
        if self.finished:
            return "Plan complete!"
        i = self.item
        return (f"{i.info.name} ({self.index + 1}/{len(self.items)})  "
                f"Set {self.set_no}/{i.sets}  Rep {self.reps_done}/{i.reps}")


def describe(plan):
    lines = [f"Plan for {plan.patient} (injured side: {plan.injured_side}, created {plan.created})"]
    for n, i in enumerate(plan.items, 1):
        ready = "" if i.info.ready else "   [not available yet: needs recordings + model]"
        lines.append(f"  {n}. {i.info.name}: {i.sets} x {i.reps}, {i.info.angle} "
                     f"{i.start:.0f} -> {i.goal:.0f} deg, side {i.side}{ready}")
    if plan.notes:
        lines.append(f"  Notes: {plan.notes}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ReMotion patient plans")
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("new", help="create or replace a patient's plan")
    new.add_argument("patient")
    new.add_argument("--injured-side", choices=["none", "left", "right"], default="none")
    new.add_argument("--add", action="append", required=True,
                     help="exercise:SETSxREPS:START-GOAL[:side], e.g. squat:2x10:120-90")
    new.add_argument("--notes", default="")
    show = sub.add_parser("show", help="print a patient's plan")
    show.add_argument("patient")
    sub.add_parser("exercises", help="list the exercise library")
    args = parser.parse_args()

    if args.cmd == "new":
        plan = PatientPlan(args.patient, [parse_item(t) for t in args.add],
                           injured_side=args.injured_side, notes=args.notes)
        print(f"Saved {save_plan(plan)}\n{describe(plan)}")
    elif args.cmd == "show":
        print(describe(load_plan(args.patient)))
    else:
        for e in EXERCISES.values():
            print(f"{e.key:15s} {e.name:24s} {e.body_part:12s} "
                  f"{'ready' if e.ready else 'needs recordings'}")
