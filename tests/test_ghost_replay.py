"""3D Ghost Replay: skeleton alignment, time-normalising, deviation, fallbacks, JSON safety, /analyze and Streamlit."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from model.dataset import landmark_features
from model.session_reps import session_reps
from therapy import ghost_replay as gr
from tests.test_clinical_insights import clock, record_squats  # noqa: F401  (clock is a fixture)
from tests.test_session_reps import STAND

assert clock  # keep the imported fixture

FULL = dict(STAND)


def pose(knee_deg=176.0, shift=(0.0, 0.0, 0.0), scale=1.0, yaw_deg=0.0, move=None):
    """33 x 3 MediaPipe-world points of a person squatting over fixed feet; knees bent to knee_deg.
    move: {index: (dx, dy, dz)}."""
    pts = np.zeros((33, 3))
    for i, p in FULL.items():
        pts[i] = p
    a = np.radians(180 - knee_deg) / 2          # shin leans forward, thigh leans back by the same angle
    for ankle, knee in ((27, 25), (28, 26)):
        pts[knee] = pts[ankle] + .45 * np.array([0, -np.cos(a), -np.sin(a)])
    hip_y, hip_z = pts[25, 1] - .45 * np.cos(a), pts[25, 2] + .45 * np.sin(a)
    drop = np.array([0, hip_y - FULL[23][1], hip_z - FULL[23][2]])
    for i in (0, 11, 12, 13, 14, 15, 16, 23, 24):  # upper body rides on the hips
        pts[i] = pts[i] + drop
    for i, d in (move or {}).items():
        pts[i] = pts[i] + np.asarray(d)
    a = np.radians(yaw_deg)                         # turn around the vertical (MediaPipe y) axis
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return (pts @ rot.T) * scale + np.asarray(shift)


def rep_sample(frames=30, depth=90.0, **kw):
    """One rep in the feature format of model/session_reps.py: [frames, 102]."""
    knees = 176 - np.sin(np.linspace(0, np.pi, frames)) * (176 - depth)
    rows = []
    for k in knees:
        pts = pose(k, **kw)
        rows.append(np.concatenate([[k / 180, k / 180, 0.0], landmark_features(pts)]))
    return np.array(rows)


def rep(sample, label="correct", best=90.0):
    return SimpleNamespace(sample=sample, label=label, best=best)


# ---------------------------------------------------------------- geometry

def test_identical_rep_has_zero_deviation():
    sample = rep_sample()
    out = gr.ghost_replay([rep(sample)], sample[None])
    r = out["reps"][0]
    assert out["status"] == "ok" and r["mean_deviation"] == 0 and r["peak_deviation"] == 0
    assert r["worst_joint"] is None and r["high_deviation_frames"] == 0


def test_shifted_scaled_and_turned_body_still_overlaps():
    ghost = rep_sample()
    moved = rep_sample(shift=(0.4, -0.2, 1.5), scale=1.7, yaw_deg=25)
    r = gr.ghost_replay([rep(moved)], ghost[None])["reps"][0]
    assert r["mean_deviation"] < 0.02                   # rounding only


def test_skeleton_stands_on_its_feet_and_hips_drop_in_a_squat():
    skel = gr.skeleton(rep_sample(depth=90))
    j = gr.NAMES.index
    feet = (skel[:, j("left_ankle")] + skel[:, j("right_ankle")]) / 2
    hip = (skel[:, j("left_hip")] + skel[:, j("right_hip")]) / 2
    assert np.allclose(feet, 0, atol=1e-9)               # feet fixed at the origin every frame
    assert np.all(skel[:, j("nose"), 2] > hip[:, 2])     # head above the hips: upright, z up
    mid = gr.FRAMES // 2
    assert hip[mid, 2] < hip[0, 2] - 0.3                  # hips lower at the bottom of the squat
    torso = np.linalg.norm((skel[0, j("left_shoulder")] + skel[0, j("right_shoulder")]) / 2 - hip[0])
    assert torso == pytest.approx(1.0, abs=0.05)


def test_camera_tilt_is_taken_out():
    """A camera tilted down makes the whole body lean; the person stands straight at the start of the rep."""
    a = np.radians(20)
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])   # about MediaPipe's x
    straight, tilted = rep_sample(), rep_sample()
    pts = tilted[:, 3:].reshape(len(tilted), 33, 3) @ tilt.T
    tilted[:, 3:] = pts.reshape(len(tilted), -1)
    skel = gr.skeleton(tilted)
    j = gr.NAMES.index
    up = (skel[0, j("left_shoulder")] + skel[0, j("right_shoulder")]) / 2
    assert abs(up[0]) < 1e-6 and abs(up[1]) < 1e-6 and up[2] > 1                  # vertical at the start
    r = gr.ghost_replay([rep(tilted)], straight[None])["reps"][0]
    assert r["mean_deviation"] < 0.05                                            # same rep, just a tilted camera


def test_deviated_joint_is_named():
    ghost = rep_sample()
    off = rep_sample(move={15: (0.0, 0.3, 0.0)})        # left wrist 30 cm lower all rep
    r = gr.ghost_replay([rep(off)], ghost[None])["reps"][0]
    assert r["worst_joint"] == "left_wrist" and r["worst_joint_deviation"] > gr.HIGH_DEVIATION
    assert r["high_deviation_frames"] == gr.FRAMES


def test_shallower_rep_deviates_most_at_the_bottom():
    ghost, shallow = rep_sample(depth=80), rep_sample(depth=130)
    r = gr.ghost_replay([rep(shallow)], ghost[None])["reps"][0]
    assert r["worst_joint"] not in ("left_ankle", "right_ankle")   # feet stay put; the body above them differs
    assert 40 <= r["peak_phase_pct"] <= 60              # the bottom of the squat is mid-rep


def test_time_normalising_makes_fast_and_slow_reps_line_up():
    slow, fast = rep_sample(frames=60), rep_sample(frames=12)
    assert gr.resample_frames(gr.joints_of(slow)).shape == (gr.FRAMES, 13, 3)
    r = gr.ghost_replay([rep(fast)], slow[None])["reps"][0]
    assert r["mean_deviation"] < 0.05


def test_resample_skips_missing_frames():
    pts = gr.joints_of(rep_sample(frames=10))
    pts[3:6, 0] = np.nan                                 # nose lost for a few frames
    out = gr.resample_frames(pts, 25)
    assert np.all(np.isfinite(out[:, 0]))


def test_ghost_is_mean_of_reference_reps():
    a, b = rep_sample(depth=80), rep_sample(depth=100)
    ghost = gr.make_ghost([a, b])
    assert np.allclose(ghost, (gr.skeleton(a) + gr.skeleton(b)) / 2, equal_nan=True)


# ---------------------------------------------------------------- fallbacks and payload

def test_missing_landmark_columns_is_unavailable(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("frame,time_s,exercise,label,left_knee,right_knee,trunk_lean\n0,0,squat,idle,170,170,2\n")
    out = gr.ghost_replay([rep(rep_sample())], rep_sample()[None], path=path)
    assert out == {"version": 1, "status": "unavailable", "caption": gr.CAPTION,
                   "reason": "this recording has no 3D landmark columns (lm0_x ...)"}


def test_empty_and_unusable_inputs_are_unavailable():
    sample = rep_sample()
    assert gr.ghost_replay([], sample[None])["status"] == "unavailable"
    assert gr.ghost_replay([rep(sample)], None)["status"] == "unavailable"
    blank = np.zeros_like(sample)                        # never saw the body
    assert gr.ghost_replay([rep(sample)], blank[None])["status"] == "unavailable"
    assert gr.ghost_replay([rep(blank)], sample[None])["status"] == "unavailable"
    short = sample[:1]                                   # a single frame still works
    assert gr.ghost_replay([rep(short)], sample[None])["status"] == "ok"


def test_nan_and_inf_never_reach_json():
    sample = rep_sample()
    bad = sample.copy()
    bad[:, 3:6] = np.nan                                 # nose missing all rep
    bad[2, 10] = np.inf
    out = gr.ghost_replay([rep(bad)], sample[None])
    text = json.dumps(out, allow_nan=False)
    assert out["status"] == "ok" and out["reps"][0]["frames"][0][0] == [None, None, None]
    assert "NaN" not in text and "Infinity" not in text


def test_payload_stays_small_and_reps_are_capped():
    sample = rep_sample()
    out = gr.ghost_replay([rep(sample)] * 50, sample[None], max_reps=40)
    assert out["reps_included"] == 40 and out["reps_skipped"] == list(range(41, 51))
    assert len(json.dumps(out, separators=(",", ":"))) < 260_000
    assert len(out["reps"][0]["frames"]) == gr.FRAMES and len(out["ghost"][0]) == len(gr.JOINTS)


def test_bounds_are_one_fixed_cube():
    b = gr.ghost_replay([rep(rep_sample(depth=60))], rep_sample()[None])["bounds"]
    sizes = [hi - lo for lo, hi in b.values()]
    assert max(sizes) - min(sizes) < 0.02


def test_rows_give_verdicts_and_most_different_rep():
    ghost = rep_sample()
    reps = [rep(ghost), rep(rep_sample(depth=130)), rep(rep_sample(depth=100))]
    rows = [{"rep": 1, "verdict": "reference", "recorded_label": "correct", "best_angle": 90.0},
            {"rep": 2, "verdict": "incorrect", "recorded_label": "incorrect", "best_angle": 130.0},
            {"rep": 3, "verdict": "correct", "recorded_label": "correct", "best_angle": 100.0}]
    out = gr.ghost_replay(reps, ghost[None], rows, source="physio_reference")
    assert out["ghost_source"] == "physio_reference" and "physio" in out["ghost_label"]
    assert [r["verdict"] for r in out["reps"]] == ["reference", "incorrect", "correct"]
    assert out["most_different_rep"] == 2


# ---------------------------------------------------------------- recorded CSV and POST /analyze

def test_real_csv_end_to_end(tmp_path, clock):  # noqa: F811
    path = record_squats(tmp_path, [(85, 85)] * 4 + [(125, 123)] * 2)
    reps = session_reps(path, "squat")
    ref = np.stack([r.sample for r in reps[:3]])
    out = gr.ghost_replay(reps, ref, path=path)
    assert out["status"] == "ok" and out["reps_included"] == 6
    devs = [r["mean_deviation"] for r in out["reps"]]
    assert max(devs[:4]) < min(devs[4:])                 # the shallow reps differ most
    json.dumps(out, allow_nan=False)


def test_analyze_adds_ghost_replay_without_changing_old_fields(tmp_path, clock, monkeypatch):  # noqa: F811
    from fastapi.testclient import TestClient
    from service import api
    from tests.test_api import FakeEncoder
    monkeypatch.setenv("REMOTION_DATA", str(tmp_path))
    path = record_squats(tmp_path, [(85, 85)] * 4 + [(120, 118)] * 2)
    api.app.dependency_overrides[api.encoder_dep] = lambda: FakeEncoder()
    try:
        r = TestClient(api.app).post("/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                                     data={"exercise": "squat"})
    finally:
        api.app.dependency_overrides.clear()
    assert r.status_code == 200, r.text
    out = r.json()
    for old in ("exercise", "reference", "reps", "counts", "summary", "threshold", "crosstab", "ignored",
                "plausible_range", "clinical_insights"):
        assert old in out
    ghost = out["ghost_replay"]
    assert ghost["status"] == "ok" and ghost["ghost_source"] == "session_reference_reps"
    assert [r["verdict"] for r in ghost["reps"][:3]] == ["reference"] * 3


def test_ghost_failure_never_breaks_analyze(monkeypatch, tmp_path):
    from service import core

    def boom(*a, **k):
        raise RuntimeError("bad skeleton")
    monkeypatch.setattr(gr, "ghost_replay", boom)
    out = core.ghost_for(tmp_path / "x.csv", [], [], None, "session_reference_reps")
    assert out == {"version": 1, "status": "error", "message": "RuntimeError: bad skeleton"}
    monkeypatch.setattr(gr, "ghost_replay", lambda *a, **k: {"x": float("nan")})
    assert core.ghost_for(tmp_path / "x.csv", [], [], None, "physio_reference")["status"] == "error"


# ---------------------------------------------------------------- Streamlit section

def _app(live_api, monkeypatch, out):
    import os
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("REMOTION_API", live_api)
    app = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=30)
    at.session_state["analysis"] = {"out": out, "exercise": "squat", "target": None, "file": "s.csv", "saved": False}
    at.run()
    return at


def test_streamlit_shows_ghost_replay_section(live_api, tmp_path, clock, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    import requests
    path = record_squats(tmp_path, [(85, 85)] * 4 + [(120, 118)] * 2)
    out = requests.post(f"{live_api}/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                        data={"exercise": "squat"}, timeout=30).json()
    at = _app(live_api, monkeypatch, out)
    assert not at.exception
    assert len(at.tabs) == 2 + 3                          # the 2 page tabs + the 3 small rep-table tabs, as before
    assert any(h.value == "3D Ghost Replay (Privacy-First)" for h in at.subheader)
    assert any("no video recorded or stored" in c.value for c in at.caption)
    pick = [s for s in at.selectbox if s.label == "Rep"][0]
    assert pick.value == out["ghost_replay"]["most_different_rep"]
    pick.set_value(1).run()
    assert not at.exception


def test_streamlit_handles_unavailable_and_missing_ghost(live_api, tmp_path, clock, monkeypatch):  # noqa: F811
    pytest.importorskip("streamlit")
    import requests
    path = record_squats(tmp_path, [(85, 85)] * 4)
    out = requests.post(f"{live_api}/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                        data={"exercise": "squat"}, timeout=30).json()
    out["ghost_replay"] = {"version": 1, "status": "unavailable", "reason": "no landmarks", "caption": gr.CAPTION}
    at = _app(live_api, monkeypatch, out)
    assert not at.exception and any("no landmarks" in c.value for c in at.caption)
    out.pop("ghost_replay")                              # older API: no section, no error
    at = _app(live_api, monkeypatch, out)
    assert not at.exception and not any(h.value.startswith("3D Ghost") for h in at.subheader)


def _app_functions():
    """The replay helpers from app/streamlit_app.py, without running the Streamlit page."""
    import os
    src = open(os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")).read()
    ns = {"VERDICT_NAMES": {}, "VERDICT_COLORS": {}}
    exec(src[src.index("GHOST_COLOR, PATIENT_COLOR"):src.index("def ghost_label")], ns)
    return ns


def test_player_keeps_the_turned_camera_while_playing():
    """Plotly's own Play redraws every frame and puts the camera back to the start view; the
    replay uses its own player, which reads the viewer's camera before drawing each frame."""
    pytest.importorskip("plotly")
    ns = _app_functions()
    sample = rep_sample()
    out = gr.ghost_replay([rep(sample), rep(rep_sample(depth=130))], sample[None])
    page = ns["ghost_player_html"](out, out["reps"][1], plotly_js="<script></script>")
    assert "getCamera()" in page and '"scene.camera": cam' in page
    frames = json.loads(page.split("const FRAMES = ")[1].split(";\n")[0])
    assert len(frames) == gr.FRAMES and len(frames[0]["x"]) == 4 and len(frames[0]["c"]) == len(gr.JOINTS)
    fig_json = json.loads(page.split("const FIG = ")[1].split(";\n")[0])
    assert "frames" not in fig_json                                     # no Plotly animation frames
    assert not fig_json["layout"].get("updatemenus") and not fig_json["layout"].get("sliders")  # one Play only
    assert ns["_plotly_js_version"]() in ns["ghost_player_html"](out, out["reps"][0])  # CDN file matches


def test_replay_opens_on_the_peak_frame_with_a_red_legend_dot():
    pytest.importorskip("plotly")
    ns = _app_functions()
    sample = rep_sample()
    out = gr.ghost_replay([rep(sample), rep(rep_sample(depth=130))], sample[None])
    r = out["reps"][1]
    start = ns["start_frame"](r, gr.FRAMES)
    assert start == round(r["peak_phase_pct"] / 100 * (gr.FRAMES - 1)) and 0 < start < gr.FRAMES - 1
    assert ns["start_frame"]({"peak_phase_pct": None}, gr.FRAMES) == gr.FRAMES // 2
    page = ns["ghost_player_html"](out, r, plotly_js="<script></script>")
    assert f"START = {start};" in page and f'value="{start}"' in page
    fig = ns["ghost_figure"](out, r)
    legend = [t for t in fig.data if t.name == "Joint far from ghost"]
    assert len(legend) == 1 and legend[0].marker.color == ns["HOT_COLOR"]
    assert not any(t.showlegend is not False and t.name == "Joints" for t in fig.data)
