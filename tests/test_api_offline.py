from __future__ import annotations

import time
from fastapi.testclient import TestClient
from backend.main import app


def test_health_and_endpoints():
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["offline_mode"] is True

        for idx, dt in enumerate(("2015-08-11", "2018-10-11", "2020-08-11", "2023-07-11")):
            t0 = time.perf_counter()
            ms = client.get("/api/v1/map-state", params={"date": dt, "horizon": "flash_20d"})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if ms.status_code == 200:
                if idx > 0:
                    assert elapsed_ms < 250.0
                talukas = ms.json()["talukas"]
                if talukas:
                    tid = talukas[0]["taluka_id"]
                    ex = client.get(f"/api/v1/taluka/{tid}/explain", params={"date": dt, "horizon": "flash_20d"})
                    assert ex.status_code == 200

        sim = client.post(
            "/api/v1/simulate-what-if",
            json={"date": "2018-10-11", "horizon": "flash_20d", "rain_delta_pct": -30.0, "temp_delta_c": 2.0},
        )
        assert sim.status_code in (200, 400, 503)

        opt = client.post(
            "/api/v1/optimize-dispatch",
            json={"date": "2018-10-11", "horizon": "flash_20d", "n_tankers": 120, "budget_lakhs": 1200.0, "reservoir_storage_pct": {}},
        )
        assert opt.status_code in (200, 400, 503)

        val = client.get("/api/v1/validation-summary")
        assert val.status_code == 200

        for lang in ("en", "mr"):
            for fmt in ("csv", "html"):
                br = client.get("/api/v1/export-briefing", params={"date": "2018-10-11", "lang": lang, "fmt": fmt})
                assert br.status_code in (200, 400, 503)


def test_optimize_dispatch_shocked_benchmark():
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/optimize-dispatch",
            json={
                "date": "2015-09-11",
                "horizon": "seasonal_1m",
                "n_tankers": 120,
                "budget_lakhs": 1200.0,
                "reservoir_storage_pct": {},
                "what_if": {
                    "date": "2015-09-11",
                    "horizon": "seasonal_1m",
                    "rain_delta_pct": -60.0,
                    "temp_delta_c": 5.0,
                },
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    bench = body.get("benchmark_vs_naive_greedy") or {}

    milp_score = float(bench.get("milp_weighted_score", 0.0))
    greedy_score = float(bench.get("greedy_weighted_score", 0.0))
    gain_pct = float(bench.get("gain_pct", 0.0))

    assert milp_score > 0.0
    assert greedy_score > 0.0
    assert gain_pct > 0.0
    assert milp_score >= greedy_score


def test_exports_validation_and_errors():
    with TestClient(app) as client:
        for lang in ("en", "mr"):
            r_csv = client.get(
                f"/api/v1/export-briefing?date=2018-10-11&horizon=flash_20d&lang={lang}&fmt=csv"
            )
            assert r_csv.status_code == 200
            assert r_csv.content.startswith(b"\xef\xbb\xbf")
            lines = r_csv.content.decode("utf-8-sig").splitlines()
            assert len(lines) == 16

            r_html = client.get(
                f"/api/v1/export-briefing?date=2018-10-11&horizon=flash_20d&lang={lang}&fmt=html"
            )
            assert r_html.status_code == 200
            assert "text/html" in r_html.headers.get("content-type", "")

        r_val = client.get("/api/v1/validation-summary")
        assert r_val.status_code == 200
        assert r_val.json()["metrics"]["mh_oct_2018_audit"]["overlap_hits"] == 75

        assert client.get("/api/v1/map-state?date=bad-date&horizon=flash_20d").status_code == 422
        assert client.get("/api/v1/taluka/NO_SUCH_ID/explain?date=2018-10-11&horizon=flash_20d").status_code == 404
