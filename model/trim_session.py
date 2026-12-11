"""
ReMotion - cut the end of a recording.

Keeps everything up to a few seconds after the last labelled exercise frame
(correct / incorrect / cheat) and drops the rest. Use it when something wrong
happened after the last label, for example an extra squat after pressing 0.

--last-rep EXERCISE cuts instead a little after the end of the last real rep (found from
the joint angle, like the live game). Use it when Q was pressed without 0 first: the
standing frames after the last rep then still carry the last label (e.g. "cheat").
--head SECONDS cuts the START instead: everything earlier than SECONDS before the first
labelled frame goes (practice or set-up movements before the recording proper, which the
hand count does not include). It can be combined with the end cut.
The original file is kept as a backup in data/bad/.

From the ReMotion folder:
    python -m model.trim_session data/raw/squat_20261128_222545.csv
    python -m model.trim_session data/raw/squat_...csv --keep 2
    python -m model.trim_session data/raw/squat_...csv --last-rep squat --keep 1
    python -m model.trim_session data/raw/squat_...csv --head 5 --keep 1000
"""
import argparse
import csv
import shutil
from pathlib import Path

BACKUP_DIR = Path("data/bad")


def trim_rows(rows, keep_seconds=3.0):
    """Rows up to keep_seconds after the last non-idle frame (all rows if none)."""
    labelled = [i for i, r in enumerate(rows) if r["label"] != "idle"]
    if not labelled:
        return rows
    end_time = float(rows[labelled[-1]]["time_s"]) + keep_seconds
    return [r for r in rows if float(r["time_s"]) <= end_time]


def cut_head(rows, seconds_before):
    """Rows from seconds_before before the first non-idle frame (all rows if none)."""
    labelled = [i for i, r in enumerate(rows) if r["label"] != "idle"]
    if not labelled:
        return rows
    start = float(rows[labelled[0]]["time_s"]) - seconds_before
    return [r for r in rows if float(r["time_s"]) >= start]


def last_rep_end_time(path, exercise, side=None):
    """Time (s) of the frame where the last real rep of the recording ended, or None."""
    from model.session_reps import session_reps
    reps = session_reps(path, exercise, side)
    if not reps:
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return float(rows[min(reps[-1].end, len(rows) - 1)]["time_s"])


def trim_file(path, keep_seconds=3.0, backup_dir=BACKUP_DIR, last_rep=None, head=None):
    """Trim one CSV in place, keeping a backup. Returns (rows before, rows after)."""
    path = Path(path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if last_rep:
        end = last_rep_end_time(path, last_rep)
        if end is None:
            raise SystemExit(f"No {last_rep} reps found in {path}; nothing trimmed.")
        kept = [r for r in rows if float(r["time_s"]) <= end + keep_seconds]
    else:
        kept = trim_rows(rows, keep_seconds)
    if head is not None:
        kept = cut_head(kept, head)
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backup_dir / f"{path.stem}_before_trim.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    return len(rows), len(kept)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--keep", type=float, default=3.0,
                        help="seconds to keep after the last exercise frame (or last rep)")
    parser.add_argument("--last-rep", metavar="EXERCISE",
                        help="cut after the last real rep of this exercise (Q pressed without 0)")
    parser.add_argument("--head", type=float, metavar="SECONDS",
                        help="also cut the start: keep only SECONDS before the first labelled frame")
    args = parser.parse_args()
    before, after = trim_file(args.path, args.keep, last_rep=args.last_rep, head=args.head)
    print(f"{args.path}: {before} -> {after} frames ({before - after} removed). "
          f"Backup in {BACKUP_DIR}/")
