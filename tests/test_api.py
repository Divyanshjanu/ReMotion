"""API tests: functional, error handling, integration with the real rep pipeline."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import api, core
from tests.test_live_fixes import make_rep
from tests.test_session_reps import record


class FakeEncoder:
    """Embedding = (average height of the left elbow, 1): small and predictable."""
    threshold = 0.05
    keras = None

    def __call__(self, X):
        X = np.asarray(X)
        z = np.stack([[x[:, 3 + 13 * 3 + 1].min(), 1.0] for x in X])
        return z / np.linalg.norm(z, axis=1, keepdims=True)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTION_DATA", str(tmp_path))
    api.app.dependency_overrides[api.encoder_dep] = lambda: FakeEncoder()
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_and_exercises(client):
    h = client.get("/health").json()
    assert h == {"status": "ok", "backend": "tflite", "threshold": 0.05}
    keys = [e["key"] for e in client.get("/exercises").json()]
    assert {"squat", "arm_raise"} <= set(keys)


def test_judge_good_rep_and_cheat(client):
    ref = [make_rep(4).tolist()] * 3
    good = client.post("/judge", json={"exercise": "arm_raise", "rep": make_rep(5).tolist(), "reference": ref})
    assert good.status_code == 200 and good.json()["verdict"] == "correct"
    assert good.json()["latency_ms"] >= 0
    lean = client.post("/judge", json={"exercise": "arm_raise", "rep": make_rep(40).tolist(), "reference": ref})
    assert lean.json()["verdict"] == "cheat" and "lean forward" in lean.json()["message"]


def test_judge_range_check(client):
    ref = [make_rep(4).tolist()] * 3
    r = client.post("/judge", json={"exercise": "arm_raise", "rep": make_rep(5).tolist(), "reference": ref,
                                    "target": 90, "best_angle": 60})
    assert r.json()["verdict"] == "incorrect" and r.json()["message"] == "Go a little higher"


@pytest.mark.parametrize("body, needle", [
    ({"exercise": "dance", "rep": make_rep().tolist(), "reference": [make_rep().tolist()]}, "unknown exercise"),
    ({"exercise": "squat", "rep": [[1, 2, 3]], "reference": [make_rep().tolist()]}, "30 frames x 102"),
    ({"exercise": "squat", "rep": make_rep().tolist(), "reference": [[["a"]]]}, "must be numbers"),
])
def test_judge_rejects_bad_input(client, body, needle):
    r = client.post("/judge", json=body)
    assert r.status_code == 400 and needle in r.json()["detail"]


def test_judge_missing_field_is_422(client):
    assert client.post("/judge", json={"exercise": "squat"}).status_code == 422


def test_nan_is_rejected(client):
    rep = make_rep()
    rep[0, 0] = np.nan
    body = json.dumps({"exercise": "squat", "rep": rep.tolist(), "reference": [make_rep().tolist()]},
                      allow_nan=True)
    r = client.post("/judge", content=body, headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)


def test_analyze_recording_end_to_end(client, tmp_path):
    path = record(tmp_path, "ana", [("0", None)] + [("1", 90)] * 5 + [("2", 50)] * 2 + [("1", 92), ("0", None)])
    r = client.post("/analyze", files={"file": ("s.csv", path.read_bytes(), "text/csv")},
                    data={"exercise": "arm_raise", "target": "80"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["reference"] == "first 3 correct reps"
    assert [x["verdict"] for x in out["reps"][:3]] == ["reference"] * 3
    assert len(out["reps"]) == 8 and sum(out["counts"].values()) == 5
    assert out["counts"]["incorrect"] + out["counts"]["form"] >= 2      # the two half raises are caught


def test_analyze_uses_saved_reference(client, tmp_path):
    path = record(tmp_path, "ana", [("0", None)] + [("1", 90)] * 4 + [("0", None)])
    ref = client.post("/references/ana/arm_raise", json={"reps": [make_rep().tolist()] * 3})
    assert ref.status_code == 201
    assert client.get("/references/ana/arm_raise").json()["reps"] == 3
    out = client.post("/analyze", files={"file": ("s.csv", path.read_bytes())},
                      data={"exercise": "arm_raise", "patient": "ana"}).json()
    assert out["reference"] == "saved physio reference" and sum(out["counts"].values()) == 4


def test_analyze_errors(client, tmp_path):
    assert client.post("/analyze", files={"file": ("e.csv", b"")}, data={"exercise": "squat"}).status_code == 400
    junk = client.post("/analyze", files={"file": ("j.csv", b"hello,world\n1,2\n")}, data={"exercise": "squat"})
    assert junk.status_code == 400 and "recording" in junk.json()["detail"]
    few = record(tmp_path, "ana", [("0", None), ("1", 90), ("0", None)])
    r = client.post("/analyze", files={"file": ("f.csv", few.read_bytes())}, data={"exercise": "arm_raise"})
    assert r.status_code == 400 and "reference" in r.json()["detail"]


def test_references_errors(client):
    assert client.get("/references/nobody/squat").status_code == 404
    assert client.get("/references/ana/dance").status_code == 400
    short = client.post("/references/ana/squat", json={"reps": [make_rep().tolist()]})
    assert short.status_code == 400 and "at least 3" in short.json()["detail"]


def test_sessions_and_patients(client, tmp_path):
    from cloud.session import SessionLog
    log = SessionLog("squat", "Ana")
    log.add_rep("correct", .9, 95, 100, best=95)
    (tmp_path / "sessions").mkdir()
    s = log.summary()
    (tmp_path / "sessions" / "ana_1.json").write_text(json.dumps(s))
    assert client.get("/patients").json() == ["Ana"]
    got = client.get("/sessions/ana").json()
    assert len(got) == 1 and got[0]["best_depth"] == 95


def test_model_unavailable_is_503(tmp_path, monkeypatch):
    def boom():
        raise FileNotFoundError("rep_encoder.tflite not found")
    monkeypatch.setattr(core, "get_encoder", boom)
    r = TestClient(api.app).get("/health")
    assert r.status_code == 503 and "not available" in r.json()["detail"]


def test_analyze_reports_crosstab_and_ignored_reps(client, tmp_path):
    # a 165 deg arm angle is outside the 40-150 deg plausible range: ignored, but still reported
    path = record(tmp_path, "ana", [("0", None)] + [("1", 90)] * 4 + [("2", 165), ("2", 55), ("0", None)])
    out = client.post("/analyze", files={"file": ("s.csv", path.read_bytes())},
                      data={"exercise": "arm_raise", "target": "80"}).json()
    assert out["crosstab"]["incorrect"]["ignored"] == 1
    assert out["ignored"][0]["recorded_label"] == "incorrect" and out["ignored"][0]["best_angle"] > 150
    assert out["plausible_range"] == [40, 150]
    assert sum(out["crosstab"]["incorrect"].values()) == 2
