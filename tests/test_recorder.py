"""Unit tests for model/recorder.py. Run with: python -m pytest"""
import csv

from model.recorder import COLUMNS, SessionRecorder


class FakeLandmark:
    def __init__(self, i):
        self.x, self.y, self.z, self.visibility = i / 100, i / 50, -i / 200, 0.9


def read_rows(path):
    with open(path) as f:
        return list(csv.reader(f))


def test_writes_header_and_rows(tmp_path):
    rec = SessionRecorder("squat", out_dir=tmp_path)
    rec.set_label("1")
    rec.write([FakeLandmark(i) for i in range(33)], 170.5, 168.2, 4.1)
    path = rec.close()

    rows = read_rows(path)
    assert rows[0] == COLUMNS
    assert len(rows) == 2
    assert len(rows[1]) == len(COLUMNS)
    assert rows[1][2:7] == ["squat", "correct", "170.5", "168.2", "4.1"]


def test_missing_person_leaves_empty_cells(tmp_path):
    rec = SessionRecorder("squat", out_dir=tmp_path)
    rec.write(None)
    rows = read_rows(rec.close())
    assert rows[1][3] == "idle"
    assert all(cell == "" for cell in rows[1][4:])


def test_unknown_key_keeps_label(tmp_path):
    rec = SessionRecorder("squat", out_dir=tmp_path)
    rec.set_label("3")
    assert rec.set_label("x") is False
    assert rec.label == "cheat"
    rec.close()


def test_file_name_starts_with_exercise(tmp_path):
    rec = SessionRecorder("knee_extension", out_dir=tmp_path)
    assert rec.close().name.startswith("knee_extension_")


def test_two_recordings_never_overwrite(tmp_path):
    first = SessionRecorder("squat", out_dir=tmp_path).close()
    second = SessionRecorder("squat", out_dir=tmp_path).close()
    assert first != second


def test_person_goes_into_the_file_name(tmp_path):
    from pathlib import Path
    from model.recorder import person_of
    path = SessionRecorder("squat", out_dir=tmp_path, person=" Mirza ").close()
    assert Path(path).name.startswith("squat_mirza_")
    assert person_of(path) == "mirza"
    assert person_of("data/raw/squat_20261128_221828.csv") is None
    assert person_of("sit_to_stand_aseem_20261130_101010.csv") == "aseem"
