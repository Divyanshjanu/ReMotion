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


def test_head_cut_drops_practice_moves_before_the_recording_proper(tmp_path):
    from model.trim_session import cut_head
    data = rows(["idle"] * 300 + ["correct"] * 20 + ["idle"] * 10, fps=10)   # first label at 30.0 s
    kept = cut_head(data, seconds_before=5)
    assert kept[0]["time_s"] == "25.0" and len(kept) == 80
    assert cut_head(rows(["idle"] * 5), 5) == rows(["idle"] * 5)


def test_head_and_tail_cut_together(tmp_path):
    path = tmp_path / "squat_x.csv"
    data = rows(["idle"] * 100 + ["cheat"] * 10 + ["idle"] * 100, fps=10)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "time_s", "label"])
        w.writeheader()
        w.writerows(data)
    before, after = trim_file(path, keep_seconds=2.0, backup_dir=tmp_path / "bad", head=3.0)
    assert (before, after) == (210, 60)                      # 7.0 s (3 s before the label) .. 12.9 s
    with open(path, newline="") as f:
        kept = list(csv.DictReader(f))
    assert kept[0]["time_s"] == "7.0" and kept[-1]["time_s"] == "12.9"
