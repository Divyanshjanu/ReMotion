"""Clinical Insights: fatigue drift, L/R asymmetry, painful arc (synthetic sessions) and POST /analyze."""
from types import SimpleNamespace

import numpy as np
import pytest

import model.recorder as recorder
from model.recorder import SessionRecorder
from model.session_reps import session_reps
from therapy import clinical_insights as ci
from therapy.exercises import get_exercise
from tests.test_session_reps import STAND, landmarks as arm_landmarks

SQUAT, ARM = get_exercise("squat"), get_exercise("arm_raise")


# ---------------------------------------------------------------- fatigue drift

def test_fatigue_clean_session_is_stable():
    rng = np.random.default_rng(0)
    best = list(85 + rng.normal(0, 2, 10))
    out = ci.fatigue_drift(best, [0.1] * 10, lower_is_better=True, threshold=0.5)
    assert out["status"] == "ok" and out["flag"] == "stable" and out["summary"] == "Stable"
    assert len(out["series"]) == 10 and out["drift_start_rep"] is None


def test_fatigue_squat_getting_shallower_is_significant_with_start_rep():
    best = [80, 81, 79, 82, 88, 94, 99, 103, 106, 108]       # knee: higher = shallower
    out = ci.fatigue_drift(best, None, lower_is_better=True)
    assert out["flag"] == "significant" and "suggest rest" in out["summary"]
    assert out["drift_start_rep"] in (5, 6) and out["rom"]["slope_deg_per_rep"] > 0
    assert out["drivers"] == ["range of motion"]


def test_fatigue_direction_arm_raise_lower_is_worse():
    falling = [95, 96, 94, 95, 90, 86, 84, 83]                  # arm: lower = less range
    assert ci.fatigue_drift(falling, None, lower_is_better=False)["flag"] == "mild"
    rising = [80, 82, 85, 88, 92, 95, 99, 101]                  # getting better: never "drift"
    assert ci.fatigue_drift(rising, None, lower_is_better=False)["flag"] == "stable"


def test_fatigue_from_form_distance_only():
    dist = [0.10, 0.12, 0.11, 0.14, 0.25, 0.45, 0.50, 0.55]       # late +0.39 = 78% of the threshold
    out = ci.fatigue_drift([90] * 8, dist, lower_is_better=False, threshold=0.5)
    assert out["flag"] == "significant" and out["drivers"] == ["form distance"]
    mild = ci.fatigue_drift([90] * 8, [0.10, 0.12, 0.11, 0.14, 0.25, 0.33, 0.40, 0.42], False, threshold=0.5)
    assert mild["flag"] == "mild"                                      # late +0.27: over 30%, under 60%


def test_fatigue_needs_four_reps():
    out = ci.fatigue_drift([90, 91, 92], [0.1, 0.1, 0.1], lower_is_better=True, threshold=0.5)
    assert out["status"] == "insufficient_reps" and out["flag"] == "insufficient_reps" and out["reps"] == 3


# ---------------------------------------------------------------- asymmetry

def squat_rep(left_peak, right_peak, frames=20):
    curve = np.concatenate([np.linspace(0, 1, frames // 2), np.linspace(1, 0, frames // 2)])
    return 175 - curve * (175 - left_peak), 175 - curve * (175 - right_peak)


def test_asymmetry_favoring_left_squat():
    reps = [squat_rep(110, 85) for _ in range(6)]               # left knee bends much less
    out = ci.lr_asymmetry(SQUAT, reps)
    assert out["flag"] == "favoring" and out["less_range_side"] == "left"
    assert out["median_si_pct"] > 15 and len(out["series"]) == 6
    assert all(s["less_range_side"] == "left" for s in out["series"])


def test_asymmetry_symmetric_squat():
    out = ci.lr_asymmetry(SQUAT, [squat_rep(85, 88) for _ in range(6)])
    assert out["flag"] == "symmetric" and out["less_range_side"] is None


def test_asymmetry_mixed_sides_is_not_consistent_favoring():
    reps = [squat_rep(110, 85), squat_rep(85, 110)] * 3        # big gaps but alternating sides
    assert ci.lr_asymmetry(SQUAT, reps)["flag"] == "symmetric"


def test_asymmetry_unilateral_arm_raise_is_not_applicable():
    reps = [(np.linspace(10, 95, 20), np.full(20, 8.0)) for _ in range(6)]   # right arm stays down
    out = ci.lr_asymmetry(ARM, reps)
    assert out["status"] == "not_applicable" and out["summary"] == "N/A — unilateral exercise"


def test_asymmetry_one_side_missing_and_too_few_reps():
    missing = [(np.linspace(175, 85, 20), np.full(20, np.nan)) for _ in range(6)]
    assert ci.lr_asymmetry(SQUAT, missing)["status"] == "insufficient_reps"
    assert ci.lr_asymmetry(SQUAT, [squat_rep(110, 85)] * 3)["status"] == "insufficient_reps"


# ---------------------------------------------------------------- painful arc

def raise_rep(fps=30.0, peak=110.0, hesitate=None, seconds=2.4):
    """Smooth raise and lower; hesitate=(lo, hi) makes the arm crawl through that band on the way up."""
    n = int(seconds * fps)
    up = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n // 2))
    angles = list(10 + up * (peak - 10))
    if hesitate is not None:
        lo, hi = hesitate
        slow = [a for a in angles if lo <= a <= hi]
        i = angles.index(slow[0])
        crawl = list(np.linspace(lo, hi, len(slow) * 6))
        angles = angles[:i] + crawl + angles[i + len(slow):]
    angles += angles[::-1][1:]
    t = np.arange(len(angles)) / fps
    return t, np.array(angles)


def test_painful_arc_smooth_reps_show_nothing():
    out = ci.painful_arc([raise_rep() for _ in range(6)])
    assert out["status"] == "ok" and out["flag"] == "none"
    assert out["summary"] == "No consistent painful arc detected" and out["profile"]


def test_painful_arc_found_in_the_same_band():
    reps = [raise_rep(hesitate=(70, 85)) for _ in range(4)] + [raise_rep() for _ in range(2)]
    out = ci.painful_arc(reps)
    assert out["flag"] == "painful_arc", out
    lo, hi = out["range_deg"]
    assert lo <= 75 and hi >= 80 and hi - lo <= 45
    assert out["confidence"] in ("medium", "high") and "Possible painful arc" in out["summary"]


def test_painful_arc_in_only_one_rep_is_not_flagged():
    reps = [raise_rep(hesitate=(70, 85))] + [raise_rep() for _ in range(5)]
    assert ci.painful_arc(reps)["flag"] == "none"


def test_painful_arc_low_frame_rate_and_tiny_reps_do_not_crash():
    out = ci.painful_arc([raise_rep(fps=6.0) for _ in range(6)])
    assert out["status"] in ("ok", "insufficient_data")
    tiny = [(np.arange(20) / 30, np.linspace(10, 20, 20))] * 5             # 10 deg: too small
    assert ci.painful_arc(tiny)["status"] == "insufficient_data"


def test_pick_reps_uses_correct_reps_in_acted_recordings():
    assert ci.pick_reps(["correct", "correct", "incorrect", "cheat", "correct"])[0] == [0, 1, 4]
    assert ci.pick_reps(["idle", "idle", "idle"])[0] == [0, 1, 2]


# ---------------------------------------------------------------- real CSV files

def squat_landmarks(left_knee, right_knee):
    """Standing pose with each knee bent to the given angle (180 = straight)."""
    pts = dict(STAND)
    for hip, knee, ankle, x, deg in ((23, 25, 27, .1, left_knee), (24, 26, 28, -.1, right_knee)):
        phi = np.radians(180 - deg)
        pts[hip], pts[knee] = (x, 0, 0), (x, .45, 0)
        pts[ankle] = (x, .45 + .45 * np.cos(phi), .45 * np.sin(phi))
    lms = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    for i, (x, y, z) in pts.items():
        lms[i] = SimpleNamespace(x=x, y=y, z=z, visibility=1.0)
    return lms


@pytest.fixture
def clock(monkeypatch):
    """The recorder stamps frames with time.time(): make it tick at exactly 30 fps."""
    tick = {"t": 0.0}

    def now():
        tick["t"] += 1 / 30
        return tick["t"]
    monkeypatch.setattr(recorder, "time", SimpleNamespace(time=now))


def record_squats(tmp_path, peaks, label="1"):
    rec = SessionRecorder("squat", out_dir=tmp_path, person="ana")
    rec.set_label("0")
    for _ in range(10):
        rec.write(squat_landmarks(176, 176))
    rec.set_label(label)
    for left, right in peaks:
        for k in np.concatenate([np.linspace(0, 1, 15), np.linspace(1, 0, 15)]):
            rec.write(squat_landmarks(176 - k * (176 - left), 176 - k * (176 - right)))
        for _ in range(8):
            rec.write(squat_landmarks(176, 176))
    rec.close()
    return rec.path


def test_end_to_end_on_a_recorded_squat_csv(tmp_path, clock):
    path = record_squats(tmp_path, [(80, 80), (82, 81), (79, 80), (81, 80), (95, 94), (104, 103), (110, 109)])
    reps = session_reps(path, "squat")
    assert len(reps) == 7
    out = ci.clinical_insights(path, "squat", reps)
    assert out["basis"] == "all reps" and out["reps_used"] == list(range(1, 8))
    assert out["fatigue"]["flag"] == "significant" and out["fatigue"]["drift_start_rep"] in (5, 6)
    assert out["asymmetry"]["flag"] == "symmetric"
    assert out["painful_arc"]["status"] in ("ok", "insufficient_data")


def test_end_to_end_favoring_from_csv(tmp_path, clock):
    path = record_squats(tmp_path, [(110, 85)] * 6)
    out = ci.clinical_insights(path, "squat", session_reps(path, "squat"))
    assert out["asymmetry"]["flag"] == "favoring" and out["asymmetry"]["less_range_side"] == "left"


def test_end_to_end_arm_raise_csv_is_unilateral(tmp_path, clock):
    rec = SessionRecorder("arm_raise", out_dir=tmp_path, person="ana")
    for key, peak in [("0", None)] + [("1", 90)] * 5 + [("0", None)]:
        rec.set_label(key)
        curve = [5] * 6 if peak is None else list(np.linspace(5, peak, 12)) + list(np.linspace(peak, 5, 12))
        for deg in curve:
            rec.write(arm_landmarks(deg), 178, 178, 2)
    rec.close()
    reps = session_reps(rec.path, "arm_raise")
    out = ci.clinical_insights(rec.path, "arm_raise", reps)
    assert out["asymmetry"]["status"] == "not_applicable"
    assert out["fatigue"]["flag"] == "stable"


# ---------------------------------------------------------------- POST /analyze

def test_analyze_adds_clinical_insights_without_changing_old_fields(tmp_path, clock, monkeypatch):
    from fastapi.testclient import TestClient
    from service import api
    from tests.test_api import FakeEncoder
    monkeypatch.setenv("REMOTION_DATA", str(tmp_path))
    api.app.dependency_overrides[api.encoder_dep] = lambda: FakeEncoder()
    try:
        path = record_squats(tmp_path, [(80, 80)] * 4 + [(95, 94), (104, 103), (110, 109)])
        r = TestClient(api.app).post("/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                                     data={"exercise": "squat"})
    finally:
        api.app.dependency_overrides.clear()
    assert r.status_code == 200, r.text
    out = r.json()
    for old in ("exercise", "reference", "reps", "counts", "summary", "threshold", "crosstab", "ignored",
                "plausible_range"):
        assert old in out
    insights = out["clinical_insights"]
    assert insights["version"] == 1 and {"fatigue", "asymmetry", "painful_arc"} <= set(insights)
    assert insights["fatigue"]["status"] == "ok"


def test_insights_failure_never_breaks_analyze(monkeypatch, tmp_path):
    from service import core

    def boom(*a, **k):
        raise RuntimeError("bad data")
    monkeypatch.setattr(ci, "clinical_insights", boom)
    out = core.insights_for(tmp_path / "x.csv", "squat", [], [], None, 0.5)
    assert out["status"] == "error" and "bad data" in out["message"]


def test_painful_arc_robust_to_angle_noise():
    """Camera angles jitter by a few degrees: smooth reps must stay unflagged, a real dwell still found."""
    rng = np.random.default_rng(1)

    def session(hesitating):
        reps = []
        for i in range(8):
            t, a = raise_rep(peak=rng.uniform(95, 115), seconds=rng.uniform(1.6, 3.2),
                             hesitate=(70, 85) if i < hesitating else None)
            reps.append((t, a + rng.normal(0, 3, len(a))))
        return ci.painful_arc(reps)["flag"]

    assert [session(0) for _ in range(10)] == ["none"] * 10
    assert [session(5) for _ in range(5)] == ["painful_arc"] * 5


# ---------------------------------------------------------------- Streamlit section

def test_streamlit_shows_clinical_insights_section(live_api, tmp_path, clock, monkeypatch):
    import os
    pytest.importorskip("streamlit")
    import requests
    from streamlit.testing.v1 import AppTest
    path = record_squats(tmp_path, [(110, 85)] * 3 + [(112, 88), (118, 95), (125, 102)])
    out = requests.post(f"{live_api}/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                        data={"exercise": "squat"}, timeout=30).json()
    assert out["clinical_insights"]["asymmetry"]["flag"] == "favoring"
    monkeypatch.setenv("REMOTION_API", live_api)
    app = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=30)
    at.session_state["analysis"] = {"out": out, "exercise": "squat", "target": None, "file": "s.csv", "saved": False}
    at.run()
    assert not at.exception
    assert any(h.value == "Clinical insights" for h in at.subheader)
    cards = " ".join(m.value for m in at.markdown)
    assert "Favoring" in cards and "Fatigue drift" in cards and "Painful arc" in cards


def test_streamlit_still_works_with_an_old_api_response(live_api, monkeypatch):
    """An API without clinical_insights (older deployment): the page renders, just without the section."""
    import os
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("REMOTION_API", live_api)
    app = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=30)
    at.session_state["analysis"] = {
        "out": {"counts": {"correct": 1, "incorrect": 0, "form": 0, "cheat": 0}, "reference": "first 3 correct reps",
                "threshold": 0.5, "crosstab": {}, "ignored": [], "plausible_range": [40, 150], "summary": None,
                "reps": [{"rep": 1, "recorded_label": "correct", "verdict": "correct", "message": None,
                          "distance": 0.1, "best_angle": 90.0, "threshold": 0.5, "part": None}]},
        "exercise": "arm_raise", "target": None, "file": "x.csv", "saved": False}
    at.run()
    assert not at.exception and not any(h.value == "Clinical insights" for h in at.subheader)



# ---------------------------------------------------------------- timestamps from a fast writer

def test_equal_timestamps_never_give_infinite_speed():
    t, a = raise_rep()
    t = np.round(t * 10) / 10                          # many frames share a timestamp
    assert ci.rep_speed_profile(t, a) is None or all(np.isfinite(list(ci.rep_speed_profile(t, a)["bands"].values())))
    assert ci.painful_arc([(np.zeros_like(t), a)] * 4)["status"] in ("ok", "insufficient_data")


def test_output_is_always_valid_json(tmp_path):
    import json
    assert ci.json_safe({"a": float("inf"), "b": [np.nan, np.float32(1.5)], "c": np.int64(3), "d": np.bool_(True)}) == \
        {"a": None, "b": [None, 1.5], "c": 3, "d": True}
    rec = SessionRecorder("squat", out_dir=tmp_path, person="ana")    # real clock: ties are likely
    rec.set_label("1")
    for _ in range(5):
        for k in np.concatenate([np.linspace(0, 1, 15), np.linspace(1, 0, 15)]):
            rec.write(squat_landmarks(176 - k * 90, 176 - k * 90))
        for _ in range(8):
            rec.write(squat_landmarks(176, 176))
    rec.close()
    with open(rec.path) as f:                           # force identical timestamps, like a fast Mac
        lines = f.read().splitlines()
    head, rows = lines[0], [l.split(",") for l in lines[1:]]
    for r in rows:
        r[1] = "0.0"
    rec.path.write_text("\n".join([head] + [",".join(r) for r in rows]) + "\n")
    out = ci.clinical_insights(rec.path, "squat", session_reps(rec.path, "squat"))
    json.dumps(out, allow_nan=False)


def test_insights_that_are_not_json_become_an_error_object(monkeypatch, tmp_path):
    from service import core
    monkeypatch.setattr(ci, "clinical_insights", lambda *a, **k: {"x": float("nan")})
    out = core.insights_for(tmp_path / "x.csv", "squat", [], [], None, 0.5)
    assert out["status"] == "error"
