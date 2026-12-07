"""
ReMotion - rep counting check: does ReMotion count the same reps as a person?

data/rep_counts.csv holds the hand counts typed in after each recording
(experiments/record_session.py). Every rep ReMotion detects in that recording is
counted, whatever its label, so missed reps AND fake reps (walking, fidgeting)
both show up as errors.

From the ReMotion folder:
    python -m experiments.count_check
"""
import argparse
import csv
from pathlib import Path

from model.session_reps import session_reps

COUNTS_FILE = Path("data/rep_counts.csv")


def check(counts_file=COUNTS_FILE, raw_dir="data/raw"):
    rows = []
    with open(counts_file, newline="") as f:
        for row in csv.DictReader(f):
            path = Path(raw_dir) / row["file"]
            if not path.exists():
                continue
            counted = len(session_reps(path, row["exercise"]))
            rows.append({**row, "hand_count": int(row["hand_count"]), "remotion": counted,
                         "error": counted - int(row["hand_count"])})
    return rows


def report(rows):
    lines = ["# Rep counting: ReMotion vs hand count", "",
             "| Recording | Exercise | Person | Hand | ReMotion | Error |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['file']} | {r['exercise']} | {r['person']} | {r['hand_count']} | "
                     f"{r['remotion']} | {r['error']:+d} |")
    if rows:
        total = sum(r["hand_count"] for r in rows)
        abs_err = sum(abs(r["error"]) for r in rows)
        exact = sum(r["error"] == 0 for r in rows)
        lines += ["", f"Total reps (hand): {total}. Total absolute error: {abs_err} "
                      f"({abs_err / max(total, 1):.1%} of reps). Recordings counted exactly: {exact}/{len(rows)}.",
                  "", "+ = ReMotion counted extra (fake) reps, - = it missed reps."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", default=str(COUNTS_FILE))
    parser.add_argument("--report", default="docs/rep_counting.md")
    args = parser.parse_args()
    text = report(check(args.counts))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text)
    print(text)
    print(f"Saved {args.report}")
