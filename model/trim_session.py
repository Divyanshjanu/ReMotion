"""
ReMotion - cut the end of a recording.

Keeps everything up to a few seconds after the last labelled exercise frame
(correct / incorrect / cheat) and drops the rest. Use it when something wrong
happened after the last label, for example an extra squat after pressing 0.
The original file is kept as a backup in data/bad/.

From the ReMotion folder:
    python -m model.trim_session data/raw/squat_20261128_222545.csv
    python -m model.trim_session data/raw/squat_...csv --keep 2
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


def trim_file(path, keep_seconds=3.0, backup_dir=BACKUP_DIR):
    """Trim one CSV in place, keeping a backup. Returns (rows before, rows after)."""
    path = Path(path)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    kept = trim_rows(rows, keep_seconds)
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
                        help="seconds to keep after the last exercise frame")
    args = parser.parse_args()
    before, after = trim_file(args.path, args.keep)
    print(f"{args.path}: {before} -> {after} frames ({before - after} removed). "
          f"Backup in {BACKUP_DIR}/")
