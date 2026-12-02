import pytest

from therapy.exercises import EXERCISES, get_exercise
from therapy.plan import PatientPlan, PlanItem, PlanProgress, load_plan, parse_item, save_plan


def test_library_has_four_exercises_all_usable_with_a_reference():
    assert set(EXERCISES) == {"squat", "sit_to_stand", "side_leg_raise", "arm_raise"}
    assert all(e.ready for e in EXERCISES.values())
    assert [k for k, e in EXERCISES.items() if e.has_cnn] == ["squat"]


def test_rep_threshold_direction():
    squat, arm = get_exercise("squat"), get_exercise("arm_raise")
    assert squat.in_rep(120) and not squat.in_rep(175) and not squat.in_rep(None)
    assert arm.in_rep(80) and not arm.in_rep(10)
    assert squat.better([100, 90, None]) == 90 and arm.better([40, 95]) == 95


def test_direction_of_better():
    squat, arm = get_exercise("squat"), get_exercise("arm_raise")
    assert squat.reached(85, 90) and not squat.reached(100, 90)
    assert arm.reached(95, 90) and not arm.reached(60, 90)


def test_plan_item_defaults_and_validation():
    item = PlanItem("squat")
    assert (item.start, item.goal) == (120.0, 90.0)
    with pytest.raises(ValueError):
        PlanItem("squat", start=90, goal=120)          # goal must be deeper for a squat
    with pytest.raises(ValueError):
        PlanItem("arm_raise", start=90, goal=45)       # goal must be higher for an arm raise
    with pytest.raises(ValueError):
        PlanItem("jumping_jacks")


def test_parse_item():
    item = parse_item("arm_raise:3x8:45-90:left")
    assert (item.exercise, item.sets, item.reps, item.start, item.goal, item.side) == \
        ("arm_raise", 3, 8, 45.0, 90.0, "left")
    assert parse_item("squat").sets == 2


def test_save_and_load_round_trip(tmp_path):
    plan = PatientPlan("Ravi K", [parse_item("squat:2x10:120-90"), parse_item("arm_raise")],
                       injured_side="left", notes="after knee surgery")
    path = save_plan(plan, tmp_path)
    assert path.name == "ravi_k.json"
    again = load_plan("Ravi K", tmp_path)
    assert again.to_dict() == plan.to_dict()
    assert [i.exercise for i in again.ready_items()] == ["squat", "arm_raise"]


def test_progress_through_sets_and_exercises():
    items = [PlanItem("squat", sets=2, reps=2), PlanItem("squat", sets=1, reps=1, start=110, goal=95)]
    p = PlanProgress(items)
    events = [p.on_correct_rep() for _ in range(5)]
    assert events == ["rep", "set_done", "rep", "exercise_done", "plan_done"]
    assert p.finished and p.status() == "Plan complete!"
