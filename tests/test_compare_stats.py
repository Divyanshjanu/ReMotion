"""Unit tests for vision/compare_stats.py."""
from vision.compare_stats import format_table, summarize


def frame(l2, r2, l3, r3):
    return {"l2": l2, "r2": r2, "l3": l3, "r3": r3, "l3s": l3, "r3s": r3}


def test_noisy_method_scores_worse():
    rows = []
    for i in range(40):
        true = 170 - 70 * (i % 20) / 20           # repeated squats down to ~100 deg
        noisy = 35 if i % 7 == 0 else true + (25 if i % 2 else -25)
        rows.append(frame(noisy, true, true, true + 2))
    s = summarize(rows)
    assert s["2D"]["avg_gap_in_squat_pct"] > s["3D depth"]["avg_gap_in_squat_pct"]
    assert s["2D"]["impossible_pct"] > 0 and s["3D depth"]["impossible_pct"] == 0
    assert s["2D"]["avg_jump_deg"] > s["3D depth"]["avg_jump_deg"]


def test_missing_frames_counted():
    rows = [frame(170, 170, None, 170), frame(170, 170, 170, 170)]
    s = summarize(rows)
    assert s["3D depth"]["missing_pct"] == 50 and s["2D"]["missing_pct"] == 0


def test_table_has_all_methods():
    text = format_table(summarize([frame(170, 170, 170, 170)]))
    assert "2D" in text and "3D depth sm." in text and "Impossible" in text
    assert "MP world 3D" not in text     # not recorded, so not shown


def test_world_method_included_when_recorded():
    row = {**frame(170, 170, 170, 170), "lw": 170, "rw": 168}
    assert "MP world 3D" in summarize([row])
