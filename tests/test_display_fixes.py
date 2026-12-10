"""Patient progress display: local session time, whole-degree axis, no 'None' in the table."""
import os
from datetime import datetime, timedelta, timezone

import pytest

from cloud import session as session_mod
from cloud.session import SessionLog
from cloud.upload import post_session


def test_session_date_uses_remotion_tz(monkeypatch):
    monkeypatch.setenv("REMOTION_TZ", "America/Toronto")
    log = SessionLog("squat", "Ana")
    log.add_rep("correct", .9, 90, 92, best=90)
    toronto = datetime.now(timezone.utc).astimezone(session_mod.ZoneInfo("America/Toronto"))
    shown = datetime.strptime(log.summary(level=1)["date"], "%Y-%m-%d %H:%M")
    assert abs(shown - toronto.replace(tzinfo=None, second=0, microsecond=0)) <= timedelta(minutes=1)


def test_session_date_without_tz_is_machine_clock():
    log = SessionLog("squat", "Ana")
    log.add_rep("correct", .9, 90, 92, best=90)
    s = log.summary(level=1)
    shown = datetime.strptime(s["date"], "%Y-%m-%d %H:%M")
    assert abs(shown - datetime.now().replace(second=0, microsecond=0)) <= timedelta(minutes=1)
    assert s["duration_s"] >= 0


def test_progress_table_has_no_none(live_api, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    log = SessionLog("squat", "Ana")           # two-sided: no level / gap given -> must show "–"
    log.add_rep("correct", .9, 57.3, 58.0, best=57.3)
    s = log.summary()
    s["level"] = None
    s["avg_symmetry_gap"] = None
    assert post_session(s, live_api)[0]
    s2 = dict(s, level=3, date="2026-12-09 21:39")  # one session with a level, one without
    assert post_session(s2, live_api)[0]
    monkeypatch.setenv("REMOTION_API", live_api)
    app = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=30).run()
    assert not at.exception
    table = at.dataframe[-1].value
    assert "Good" in table.columns and "Best angle (deg)" in table.columns
    text = table.astype(str).to_numpy().ravel().tolist()
    assert "None" not in text and "nan" not in text and "57.3" in text
    assert "3" in text and "3.0" not in text           # level as a whole number
    assert table["Side"].iloc[0] == "Both"

