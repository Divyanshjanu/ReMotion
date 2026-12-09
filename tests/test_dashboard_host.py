from cloud.dashboard import app as dash


class FakeApp:
    def run(self, **kwargs):
        self.kwargs = kwargs


def test_default_is_this_computer_only(capsys):
    fake = FakeApp()
    dash.main([], app=fake)
    assert fake.kwargs == {"host": "127.0.0.1", "port": 5000, "debug": False}
    assert "http://127.0.0.1:5000" in capsys.readouterr().out


def test_host_all_opens_to_the_network(capsys, monkeypatch):
    monkeypatch.setattr(dash.socket, "gethostname", lambda: "remotion")
    fake = FakeApp()
    dash.main(["--host", "0.0.0.0", "--port", "8000"], app=fake)
    assert fake.kwargs["host"] == "0.0.0.0" and fake.kwargs["port"] == 8000
    out = capsys.readouterr().out
    assert "http://remotion.local:8000" in out and "no login" in out


def test_real_server_answers_on_the_network_address(tmp_path):
    """Start the real app on 0.0.0.0 (random free port) and fetch a page from it."""
    import threading
    import urllib.request
    from werkzeug.serving import make_server
    server = make_server("0.0.0.0", 0, dash.create_app(tmp_path, tmp_path / "plans"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=5).read()
        assert b"Physiotherapist Dashboard" in page
    finally:
        server.shutdown()
