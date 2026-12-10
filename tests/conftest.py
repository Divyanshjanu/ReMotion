import threading

import pytest


@pytest.fixture(autouse=True)
def no_cloud_env(monkeypatch):
    """Tests use local folders only, even if this shell has Azure / API variables exported."""
    for name in ("AZURE_STORAGE_CONNECTION_STRING", "REMOTION_STORAGE_CONTAINER", "REMOTION_API_KEY", "REMOTION_TZ"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def live_api(tmp_path, monkeypatch):
    """The real API served over HTTP on a free port (fake encoder), for system and load tests."""
    import uvicorn
    from service import api
    from tests.test_api import FakeEncoder
    monkeypatch.setenv("REMOTION_DATA", str(tmp_path))
    api.app.dependency_overrides[api.encoder_dep] = lambda: FakeEncoder()
    config = uvicorn.Config(api.app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        pass
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5)
    api.app.dependency_overrides.clear()
