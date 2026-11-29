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


def plan_form(**over):
    form = {"patient": "Ravi", "injured_side": "left", "notes": "knee",
            "squat_on": "on", "squat_sets": "2", "squat_reps": "10", "squat_start": "120",
            "squat_goal": "90", "squat_side": "both", "squat_rest": "30"}
    form.update(over)
    return form


def test_physio_can_create_a_plan_in_the_dashboard(tmp_path):
    from therapy.plan import load_plan
    client = create_app(tmp_path / "sessions", tmp_path / "plans").test_client()
    assert b"New plan" in client.get("/plans").data
    resp = client.post("/plans", data=plan_form())
    assert resp.status_code == 302
    plan = load_plan("Ravi", tmp_path / "plans")
    assert [(i.exercise, i.sets, i.reps, i.goal) for i in plan.items] == [("squat", 2, 10, 90.0)]
    assert b"Ravi" in client.get("/plans?saved=Ravi").data
    assert b"Edit plan" in client.get("/plans?patient=Ravi").data


def test_bad_plan_shows_error_and_keeps_input(tmp_path):
    client = create_app(tmp_path / "sessions", tmp_path / "plans").test_client()
    resp = client.post("/plans", data=plan_form(squat_goal="130"))   # goal shallower than start
    assert resp.status_code == 400
    assert b"goal angle must be smaller" in resp.data and b"Ravi" in resp.data
    assert client.post("/plans", data={"patient": "Ravi"}).status_code == 400   # no exercise


def test_dashboard_shows_plan_progress(tmp_path):
    from cloud.upload import save_local
    from therapy.plan import PatientPlan, PlanItem, save_plan
    save_plan(PatientPlan("Ravi", [PlanItem("squat", start=120, goal=90)]), tmp_path / "plans")
    log = make_log()
    log.patient = "Ravi"
    summary = log.summary(level=2, steps=3, goal_angle=90)
    summary["best_depth"] = 105.0                     # halfway from 120 to 90
    save_local(summary, tmp_path / "sessions")
    page = create_app(tmp_path / "sessions", tmp_path / "plans").test_client().get("/?patient=Ravi").data
    assert b"Plan for Ravi" in page and b"50%" in page


def test_patient_names_ignore_capitals(tmp_path):
    from cloud.upload import load_local, save_local
    from therapy.plan import PatientPlan, PlanItem, save_plan
    log = make_log()
    log.patient = "Divyansh"
    save_local(log.summary(), tmp_path / "sessions")
    save_plan(PatientPlan("divyansh", [PlanItem("squat")]), tmp_path / "plans")
    assert len(load_local(tmp_path / "sessions", "DIVYANSH ")) == 1
    page = create_app(tmp_path / "sessions", tmp_path / "plans").test_client().get("/").data
    assert page.lower().count(b">divyansh</a>") == 1
