import csv

from model.trim_session import trim_file, trim_rows


def rows(labels, fps=10):
    return [{"frame": str(i), "time_s": str(i / fps), "label": l} for i, l in enumerate(labels)]


def test_trim_keeps_a_few_seconds_after_last_exercise_frame():
    data = rows(["idle"] * 5 + ["cheat"] * 5 + ["idle"] * 100)   # last cheat at 0.9 s
    kept = trim_rows(data, keep_seconds=1.0)
    assert kept[-1]["time_s"] == "1.9" and len(kept) == 20


def test_trim_leaves_idle_only_recordings_alone():
    data = rows(["idle"] * 30)
    assert trim_rows(data) == data


def test_trim_file_writes_backup(tmp_path):
    path = tmp_path / "squat_x.csv"
    data = rows(["correct"] * 3 + ["idle"] * 200)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "label"])
        w.writeheader()
        w.writerows(data)
    before, after = trim_file(path, keep_seconds=0.5, backup_dir=tmp_path / "bad")
    assert (before, after) == (203, 8)
    assert (tmp_path / "bad" / "squat_x_before_trim.csv").exists()
