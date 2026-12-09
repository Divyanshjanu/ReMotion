"""System tests: Streamlit app -> HTTP -> API -> model, all real except the encoder weights."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")


def test_app_loads_and_shows_model_info(live_api, monkeypatch):
    monkeypatch.setenv("REMOTION_API", live_api)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("ReMotion" in m.value and "rm-hero" in m.value for m in at.markdown)
    assert any(m.value == "0.05" or m.value == 0.05 for m in at.sidebar.metric)
    assert len(at.tabs) == 2


def test_app_shows_clear_error_when_api_is_down(monkeypatch):
    monkeypatch.setenv("REMOTION_API", "http://127.0.0.1:9")          # nothing listens there
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "Cannot reach the ReMotion API" in at.error[0].value


def test_app_patient_progress(live_api, monkeypatch, tmp_path):
    import json
    from cloud.session import SessionLog
    log = SessionLog("arm_raise", "ana", side="left")
    log.add_rep("correct", .9, best=88, best_left=88, best_right=5)
    s = log.summary()
    (tmp_path / "sessions").mkdir(exist_ok=True)
    (tmp_path / "sessions" / "a.json").write_text(json.dumps(s))
    monkeypatch.setenv("REMOTION_API", live_api)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Arm raise" in h.value for h in at.subheader)
