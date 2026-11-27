"""Unit tests for the session summary, local storage and dashboard."""
import json

from cloud.dashboard.app import create_app
from cloud.session import SessionLog
from cloud.upload import load_local, save_local


def make_log():
    log = SessionLog(patient="test")
    log.add_rep("correct", 0.9, 95, 100, 5)
    log.add_rep("correct", 0.8, 90, 99, 6)
    log.add_rep("incorrect", 0.7, 140, 142, 4)
    log.add_rep("cheat", 0.6, 100, 104, 30)
    log.add_rep("idle", 0.9)
    return log


def test_summary_numbers():
    s = make_log().summary(level=2, steps=2, goal_angle=90)
    assert s["reps_total"] == 4            # idle is not a rep
    assert s["reps_correct"] == 2 and s["reps_incorrect"] == 1 and s["reps_cheat"] == 1
    assert s["best_depth"] == 90           # deepest good rep
    assert s["avg_depth"] == 92.5
    assert s["avg_symmetry_gap"] > 0


def test_no_good_reps_gives_empty_depth():
    log = SessionLog()
    log.add_rep("cheat", 0.6, 100, 104, 30)
    s = log.summary()
    assert s["best_depth"] is None and s["avg_symmetry_gap"] is None


def test_save_and_load_local(tmp_path):
    s = make_log().summary()
    path = save_local(s, folder=tmp_path)
    assert json.loads(path.read_text())["reps_correct"] == 2
    save_local(s, folder=tmp_path)                       # same second: must not overwrite
    assert len(load_local(tmp_path)) == 2
    assert load_local(tmp_path, patient="someone_else") == []


def test_dashboard_pages(tmp_path):
    client = create_app(tmp_path).test_client()
    assert b"No sessions yet" in client.get("/").data
    save_local(make_log().summary(level=1), folder=tmp_path)
    page = client.get("/").data
    assert b"Physiotherapist Dashboard" in page and b"1 session" in page


def test_charts_are_inline_svg(tmp_path):
    save_local(make_log().summary(level=1), folder=tmp_path)
    page = create_app(tmp_path).test_client().get("/").data
    assert page.count(b"<svg") == 3
    assert b"cdn." not in page        # works offline
