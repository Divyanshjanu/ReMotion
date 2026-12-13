"""
ReMotion - run the 3D Ghost Replay on real recordings (data/raw) and print what it finds,
to check it works on actual OAK-D CSVs: no crashes, a small payload, sensible deviations.

The exercise comes from the file name. Reps are cut exactly like POST /analyze does, and the
ghost is built the same way: the patient's saved physio reference (data/references) if there
is one, otherwise the first 3 reps recorded as correct in the file.

From the ReMotion folder:
    python -m experiments.ghost_check
    python -m experiments.ghost_check "data/raw/squat_*.csv"
"""
import argparse
import glob
import json
import sys

import numpy as np

from model.recorder import exercise_of, person_of
from model.reference import load_reference
from model.session_reps import session_reps
from therapy.ghost_replay import ghost_replay

REF_REPS = 3


def ghost_for_file(path, exercise, references_dir=None):
    reps = session_reps(path, exercise)
    if not reps:
        return None, "no reps"
    person = person_of(path)
    saved = load_reference(person, exercise, references_dir) if person else None
    if saved is not None:
        return ghost_replay(reps, saved.reps, source="physio_reference", path=path), None
    first = [r.sample for r in reps if r.label == "correct"][:REF_REPS]
    if not first:
        return None, "no rep recorded as correct to build the ghost from"
    return ghost_replay(reps, np.stack(first), source="session_reference_reps", path=path), None


def check(pattern, references_dir=None):
    lines, errors = [], 0
    for path in sorted(glob.glob(pattern)):
        exercise = exercise_of(path)
        if exercise is None:
            continue
        try:
            out, why = ghost_for_file(path, exercise, references_dir)
            if out is None:
                lines.append(f"{path}  [{exercise}]  skipped: {why}")
                continue
            kb = len(json.dumps(out, allow_nan=False, separators=(",", ":"))) / 1024
            if out["status"] != "ok":
                lines.append(f"{path}  [{exercise}]  {out['status']}: {out.get('reason')}  ({kb:.1f} KB)")
                continue
            reps = {r["rep"]: r for r in out["reps"]}
            most = reps[out["most_different_rep"]]
            devs = [r["mean_deviation"] for r in out["reps"] if r["mean_deviation"] is not None]
            lines.append(
                f"{path}  [{exercise}]  ok  {kb:.1f} KB  ghost: {out['ghost_source']} ({out['ghost_reps']} reps)\n"
                f"  reps {out['reps_included']}/{out['reps_total']}, mean deviation "
                f"{np.median(devs):.2f} median, {max(devs):.2f} max (torso lengths)\n"
                f"  most different: rep {most['rep']} ({most['recorded_label']}), "
                f"{most['worst_joint']} at {most['peak_phase_pct']}% of the rep")
        except Exception as err:                     # report and keep going: the point is to find these
            errors += 1
            lines.append(f"{path}  [{exercise}]  ERROR {type(err).__name__}: {err}")
    return lines, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pattern", nargs="?", default="data/raw/*.csv")
    parser.add_argument("--references", default=None, help="folder of saved physio references (default data/references)")
    args = parser.parse_args()
    lines, errors = check(args.pattern, args.references)
    print("\n".join(lines))
    print(f"\n{len(lines)} recordings, {errors} errors")
    sys.exit(1 if errors else 0)
