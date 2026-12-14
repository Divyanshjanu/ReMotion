"""
Performance and load tests on the running API (HTTP, many clients at once).
Run with more load:  REMOTION_LOAD_CLIENTS=50 REMOTION_LOAD_REQUESTS=20 python -m pytest tests/test_load.py -s
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from tests.test_live_fixes import make_rep

CLIENTS = int(os.environ.get("REMOTION_LOAD_CLIENTS", 10))
PER_CLIENT = int(os.environ.get("REMOTION_LOAD_REQUESTS", 5))


def test_judge_under_concurrent_load(live_api):
    body = {"exercise": "squat", "rep": make_rep(8).tolist(), "reference": [make_rep(5).tolist()] * 3}

    def client(_):
        times, codes = [], []
        with requests.Session() as s:
            for _ in range(PER_CLIENT):
                t0 = time.perf_counter()
                r = s.post(f"{live_api}/judge", json=body, timeout=30)
                times.append((time.perf_counter() - t0) * 1000)
                codes.append(r.status_code)
        return times, codes

    t0 = time.perf_counter()
    with ThreadPoolExecutor(CLIENTS) as pool:
        results = list(pool.map(client, range(CLIENTS)))
    wall = time.perf_counter() - t0
    times = np.concatenate([t for t, _ in results])
    codes = [c for _, cs in results for c in cs]
    print(f"\n{len(codes)} requests, {CLIENTS} clients: {len(codes) / wall:.0f} req/s, "
          f"p50 {np.percentile(times, 50):.1f} ms, p95 {np.percentile(times, 95):.1f} ms")
    assert codes.count(200) == len(codes)                     # no errors under load
    assert np.percentile(times, 95) < 2000                    # generous: shared CI machines vary


def test_bad_requests_do_not_break_the_server(live_api):
    for _ in range(20):
        assert requests.post(f"{live_api}/judge", json={"exercise": "squat", "rep": [1], "reference": [1]},
                             timeout=10).status_code == 400
    assert requests.get(f"{live_api}/health", timeout=10).status_code == 200


def test_analyze_under_concurrent_load(live_api, tmp_path, monkeypatch):
    """Whole recordings (with Clinical insights and Ghost Replay) from several clients at once."""
    import model.recorder as recorder
    from types import SimpleNamespace
    from tests.test_clinical_insights import record_squats
    tick = {"t": 0.0}

    def clock():
        tick["t"] += 1 / 30
        return tick["t"]
    monkeypatch.setattr(recorder, "time", SimpleNamespace(time=clock))
    csv = record_squats(tmp_path, [(85, 85)] * 4 + [(120, 118)] * 2).read_bytes()
    clients, per_client = max(2, CLIENTS // 2), max(1, PER_CLIENT // 2)

    def client(_):
        times, codes = [], []
        with requests.Session() as s:
            for _ in range(per_client):
                t0 = time.perf_counter()
                r = s.post(f"{live_api}/analyze", files={"file": ("s.csv", csv, "text/csv")},
                           data={"exercise": "squat"}, timeout=60)
                times.append((time.perf_counter() - t0) * 1000)
                codes.append(r.status_code if r.status_code != 200 or
                             r.json()["ghost_replay"]["status"] == "ok" else 0)
        return times, codes

    t0 = time.perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        results = list(pool.map(client, range(clients)))
    wall = time.perf_counter() - t0
    times = np.concatenate([t for t, _ in results])
    codes = [c for _, cs in results for c in cs]
    print(f"\n/analyze: {len(codes)} recordings, {clients} clients: {len(codes) / wall:.1f} req/s, "
          f"p50 {np.percentile(times, 50):.0f} ms, p95 {np.percentile(times, 95):.0f} ms")
    assert codes.count(200) == len(codes)                     # every recording analysed, extras included
    assert np.percentile(times, 95) < 10000                   # generous: shared CI machines vary
