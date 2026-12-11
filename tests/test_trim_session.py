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


def test_last_rep_cut_drops_standing_frames_that_kept_the_last_label(tmp_path, monkeypatch):
    """Q pressed without 0: standing frames after the last rep are still 'cheat' -> cut them."""
    import model.session_reps as sr
    from model import trim_session
    path = tmp_path / "squat_x.csv"
    data = rows(["idle"] * 10 + ["cheat"] * 90, fps=10)      # rep ends at frame 40, then stands
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "label"])
        w.writeheader()
        w.writerows(data)

    class Rep:
        end = 40

    monkeypatch.setattr(sr, "session_reps", lambda p, ex, side=None: [Rep()])
    before, after = trim_session.trim_file(path, keep_seconds=1.0, backup_dir=tmp_path / "bad", last_rep="squat")
    assert (before, after) == (100, 51)                       # up to 4.0 s + 1 s kept
    with open(path, newline="") as f:
        assert list(csv.DictReader(f))[-1]["time_s"] == "5.0"
