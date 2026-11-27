"""Unit tests for vision/cheat_detector.py. Run with: python -m pytest"""
from vision.cheat_detector import RepTracker


def run(tracker, frames):
    """Feed (knee_angle, trunk_lean) frames and collect finished rep results."""
    return [r for r in (tracker.update(k, t) for k, t in frames) if r]


def test_clean_squat_is_good():
    t = RepTracker()
    assert run(t, [(175, 5), (130, 8), (90, 10), (130, 8), (175, 5)]) == ["good"]
    assert t.good_reps == 1 and t.cheat_reps == 0


def test_leaning_squat_is_cheat():
    t = RepTracker()
    assert run(t, [(175, 5), (130, 15), (90, 35), (130, 20), (175, 5)]) == ["cheat"]
    assert t.cheat_reps == 1 and t.history[0]["worst_lean"] == 35


def test_half_squat_is_not_counted():
    t = RepTracker()
    assert run(t, [(175, 5), (130, 5), (120, 5), (175, 5)]) == []
    assert t.total_reps == 0


def test_lean_while_standing_does_not_spoil_next_rep():
    t = RepTracker()
    # Leaning while just standing around, then a clean squat
    assert run(t, [(175, 40), (175, 5), (90, 10), (175, 5)]) == ["good"]


def test_missing_knee_angle_is_ignored():
    t = RepTracker()
    assert run(t, [(175, 5), (None, None), (90, 10), (None, 10), (175, 5)]) == ["good"]


def test_unknown_lean_still_counts_rep():
    t = RepTracker()
    assert run(t, [(175, None), (90, None), (175, None)]) == ["good"]
