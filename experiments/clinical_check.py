"""
ReMotion - run Clinical Insights on real recordings (data/raw) and print what it finds,
to check it works on actual OAK-D CSVs: no crashes, and flags that make sense.

The exercise comes from the file name (squat_..., arm_raise_...). Reps are cut exactly like
POST /analyze does. The form distance is left out here (it needs the rep encoder and a
reference); fatigue then uses range of motion only.

From the ReMotion folder:
    python -m experiments.clinical_check
    python -m experiments.clinical_check "data/raw/squat_*.csv"
"""
import argparse
import glob
import sys

from model.recorder import exercise_of
from model.session_reps import session_reps
from therapy.clinical_insights import clinical_insights


def check(pattern):
    rows = []
    for path in sorted(glob.glob(pattern)):
        exercise = exercise_of(path)
        if exercise is None:
            continue
        try:
            reps = session_reps(path, exercise)
            if not reps:
                rows.append((path, exercise, 0, "-", "no reps", "-", "-"))
                continue
            out = clinical_insights(path, exercise, reps)
            rows.append((path, exercise, len(out["reps_used"]), out["basis"].split(" (")[0],
                         out["fatigue"]["summary"], out["asymmetry"]["summary"], out["painful_arc"]["summary"]))
        except Exception as err:                     # report and keep going: the point is to find these
            rows.append((path, exercise, 0, "-", f"ERROR {type(err).__name__}: {err}", "-", "-"))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pattern", nargs="?", default="data/raw/*.csv")
    args = parser.parse_args()
    rows = check(args.pattern)
    errors = 0
    for path, exercise, n, basis, fatigue, asym, arc in rows:
        print(f"\n{path}  [{exercise}, {n} reps: {basis}]")
        print(f"  fatigue:     {fatigue}")
        print(f"  asymmetry:   {asym}")
        print(f"  painful arc: {arc}")
        errors += fatigue.startswith("ERROR")
    print(f"\n{len(rows)} recordings, {errors} errors")
    sys.exit(1 if errors else 0)
