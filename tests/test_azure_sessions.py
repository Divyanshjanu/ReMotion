"""Sessions end to end: storage backends (local / Azure Blob, mocked), POST /sessions,
upload from the Pi game (HTTP mocked), and the Save button in the web app."""
import io
import json
import os
import sys
import urllib.error
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cloud import storage, upload
from cloud.session import SessionLog
from service import api
from tests.test_api import FakeEncoder
from tests.test_session_reps import record


def summary(patient="Ana", exercise="squat", correct=2, side=None):
    log = SessionLog(exercise, patient, side=side)
    for _ in range(correct):
        log.add_rep("correct", .9, 90, 92, best=90)
    log.add_rep("incorrect", .8, 120, 121, best=120)
    return log.summary(level=1)


class FakeContainer:
    """Stands in for azure.storage.blob.ContainerClient."""

    def __init__(self):
        self.blobs, self.created = {}, False

    def exists(self):
        return self.created

    def create_container(self):
        self.created = True

    def upload_blob(self, name, data, overwrite=False):
        assert overwrite or name not in self.blobs
        self.blobs[name] = data

    def list_blobs(self, name_starts_with=None):
        return [SimpleNamespace(name=n) for n in sorted(self.blobs)
                if name_starts_with is None or n.startswith(name_starts_with)]

    def download_blob(self, name):
        return SimpleNamespace(readall=lambda: self.blobs[name])


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTION_DATA", str(tmp_path))
    api.app.dependency_overrides[api.encoder_dep] = lambda: FakeEncoder()
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


# ---------- storage ----------
def test_local_store_save_load_and_safe_names(tmp_path):
    store = storage.LocalSessionStore(tmp_path)
    name = store.save(summary(patient="../../etc/Ana"))
    assert "/" not in name and ".." not in name and (tmp_path / name).exists()
    store.save(summary(patient="Bob"))
    (tmp_path / "broken.json").write_text("{not json")
    assert len(store.load()) == 2
    assert [s["patient"] for s in store.load("bob ")] == ["Bob"]


def test_blob_store_save_and_load():
    fake = FakeContainer()
    store = storage.BlobSessionStore(fake)
    a1 = store.save(summary("Ana"))
    store.save(summary("Bob"))
    assert a1.startswith("ana/") and a1.endswith(".json")
    assert len(store.load()) == 2
    assert [s["patient"] for s in store.load("ANA")] == ["Ana"]


def test_no_connection_string_means_local_and_no_azure_import(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "azure.storage.blob", None)       # importing it would fail
    store = storage.session_store(tmp_path)
    assert store.kind == "local" and store.folder == tmp_path / "sessions"


def test_connection_string_means_blob(tmp_path, monkeypatch):
    fake = FakeContainer()
    module = ModuleType("azure.storage.blob")
    module.ContainerClient = SimpleNamespace(from_connection_string=lambda conn, container: (
        fake if (conn, container) == ("UseDevelopmentStorage=true", "physio") else None))
    monkeypatch.setitem(sys.modules, "azure", ModuleType("azure"))
    monkeypatch.setitem(sys.modules, "azure.storage", ModuleType("azure.storage"))
    monkeypatch.setitem(sys.modules, "azure.storage.blob", module)
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true")
    monkeypatch.setenv("REMOTION_STORAGE_CONTAINER", "physio")
    storage._blob_store.cache_clear()
    try:
        store = storage.session_store(tmp_path)
        assert store.kind == "blob" and store.client is fake and fake.created    # container made once
    finally:
        storage._blob_store.cache_clear()


# ---------- API ----------
def test_post_session_then_read_it_back(client):
    r = client.post("/sessions", json=summary("Ana"))
    assert r.status_code == 201 and r.json()["storage"] == "local"
    client.post("/sessions", json=summary("ana ", exercise="arm_raise", side="left"))
    assert client.get("/patients").json() == ["Ana"]
    got = client.get("/sessions/ana").json()
    assert len(got) == 2 and got[0]["reps_correct"] == 2 and got[0]["reps"]       # extra keys kept


@pytest.mark.parametrize("change, needle", [
    ({"exercise": "dance"}, "unknown exercise"),
    ({"patient": "   "}, "blank"),
    ({"reps_total": -1}, "greater than or equal"),
    ({"side": "middle"}, "side must be"),
    ({"date": "x"}, "at least 10"),
])
def test_post_session_validation(client, change, needle):
    body = {**summary(), **change}
    r = client.post("/sessions", json=body)
    assert r.status_code == 422 and needle in json.dumps(r.json())


def test_post_session_missing_field(client):
    body = summary()
    del body["reps_correct"]
    assert client.post("/sessions", json=body).status_code == 422


def test_api_key_only_when_configured(client, monkeypatch):
    monkeypatch.setenv("REMOTION_API_KEY", "s3cret")
    assert client.post("/sessions", json=summary()).status_code == 401
    assert client.post("/sessions", json=summary(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/sessions", json=summary(), headers={"X-API-Key": "s3cret"}).status_code == 201
    assert client.get("/patients").status_code == 200                     # reading stays open


def test_api_uses_blob_storage_when_configured(client, monkeypatch):
    fake = storage.BlobSessionStore(FakeContainer())
    monkeypatch.setattr(storage, "session_store", lambda data_dir: fake)
    r = client.post("/sessions", json=summary("Ana"))
    assert r.json()["storage"] == "blob" and len(fake.client.blobs) == 1
    assert client.get("/patients").json() == ["Ana"]
    assert len(client.get("/sessions/ana").json()) == 1


def test_analyze_returns_a_summary_that_can_be_saved(client, tmp_path):
    path = record(tmp_path, "ana", [("0", None)] + [("1", 90)] * 5 + [("2", 50)] * 2 + [("0", None)])
    out = client.post("/analyze", files={"file": ("s.csv", path.read_bytes())},
                      data={"exercise": "arm_raise", "patient": "Ana", "target": "80", "side": "left"}).json()
    s = out["summary"]
    assert s["patient"] == "Ana" and s["exercise"] == "arm_raise" and s["side"] == "left"
    assert s["source"] == "upload" and s["goal_angle"] == 80
    assert s["reps_total"] == sum(out["counts"].values())                  # reference reps left out
    assert s["reps_correct"] == out["counts"]["correct"]
    assert client.post("/sessions", json=s).status_code == 201
    assert client.get("/sessions/ana").json()[0]["source"] == "upload"


def test_analyze_without_patient_has_no_summary(client, tmp_path):
    path = record(tmp_path, "ana", [("0", None)] + [("1", 90)] * 4 + [("0", None)])
    out = client.post("/analyze", files={"file": ("s.csv", path.read_bytes())}, data={"exercise": "arm_raise"}).json()
    assert out["summary"] is None
    bad = client.post("/analyze", files={"file": ("s.csv", path.read_bytes())},
                      data={"exercise": "arm_raise", "side": "up"})
    assert bad.status_code == 400


# ---------- upload from the Pi ----------
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_post_session_sends_json_and_key(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen.update(url=request.full_url, body=json.loads(request.data), key=request.get_header("X-api-key"),
                    method=request.get_method(), timeout=timeout)
        return FakeResponse(b'{"saved": "ana/x.json", "storage": "blob"}')

    monkeypatch.setattr(upload.urllib.request, "urlopen", fake_urlopen)
    ok, message = upload.post_session(summary(), "https://api.example/", api_key="k", timeout=3)
    assert ok and "blob" in message
    assert seen == {"url": "https://api.example/sessions", "body": summary() | {"date": seen["body"]["date"],
                    "duration_s": seen["body"]["duration_s"]}, "key": "k", "method": "POST", "timeout": 3}


def test_offline_pi_keeps_local_copy_and_does_not_crash(tmp_path, monkeypatch, capsys):
    def offline(request, timeout):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(upload.urllib.request, "urlopen", offline)
    path, doc_id, result = upload.save_session(summary(), api_url="https://api.example", folder=tmp_path)
    assert path.exists() and doc_id is None and result[0] is False
    assert "WARNING" in capsys.readouterr().out


def test_refused_upload_reports_http_error(monkeypatch):
    def refused(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"detail":"key"}'))

    monkeypatch.setattr(upload.urllib.request, "urlopen", refused)
    ok, message = upload.post_session(summary(), "https://api.example")
    assert not ok and "401" in message


def test_no_api_url_means_local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(upload.urllib.request, "urlopen", lambda *a, **k: pytest.fail("no upload expected"))
    path, doc_id, result = upload.save_session(summary(), folder=tmp_path)
    assert path.exists() and result is None


def test_upload_reaches_a_real_api(live_api, tmp_path):
    ok, message = upload.post_session(summary("Ravi"), live_api)
    assert ok and "local" in message
    saved = list((tmp_path / "sessions").glob("*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["patient"] == "Ravi"


def test_play_accepts_api_url():
    import inspect
    from experiments import play
    params = inspect.signature(play.main).parameters
    assert "api_url" in params and "api_key" in params


# ---------- Save button in the web app ----------
def test_save_button_sends_the_summary(live_api, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("REMOTION_API", live_api)
    app = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=30)
    s = summary("Mira", exercise="arm_raise", side="right")
    at.session_state["analysis"] = {
        "out": {"counts": {"correct": 2, "incorrect": 1, "form": 0, "cheat": 0}, "reference": "first 3 correct reps",
                "threshold": 0.5, "crosstab": {},
                "reps": [{"rep": 1, "recorded_label": "correct", "verdict": "correct", "message": None,
                          "distance": 0.1, "best_angle": 90.0, "threshold": 0.5, "part": None}], "ignored": [], "plausible_range": [40, 150],
                "summary": s},
        "exercise": "arm_raise", "target": None, "file": "x.csv", "saved": False}
    at.run()
    assert not at.exception
    button = [b for b in at.button if b.label == "Save session to Patient progress"][0]
    button.click().run()
    assert not at.exception and any("Saved" in m.value for m in at.success)
    saved = list((tmp_path / "sessions").glob("*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["patient"] == "Mira"


def test_upload_waits_for_azure_cold_start(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["timeout"] = timeout
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(upload.urllib.request, "urlopen", fake_urlopen)
    ok, message = upload.post_session(summary(), "https://api.example")
    assert seen["timeout"] >= 20 and not ok and "kept the local copy" in message
