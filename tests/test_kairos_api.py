from __future__ import annotations

import time
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    root = app.router.lifespan_context
    parquet_path = __import__("pathlib").Path("kairos_features_2002_2024.parquet")
    if not parquet_path.exists():
        dates = ["2015-08-11", "2018-10-11", "2020-08-11", "2023-07-11"]
        rows = []
        for d in dates:
            for i in range(1, 77):
                tid = f"T{i:03d}"
                rows.append({
                    "date": d,
                    "taluka_id": tid,
                    "taluka_name": f"Taluka_{i}",
                    "district_name": "Latur",
                    "spi_1m": -1.2 if d != "2020-08-11" else 0.8,
                    "spei_1m": -1.4 if d != "2020-08-11" else 0.6,
                    "sma_z": -1.1,
                    "vpd_z": 0.9,
                    "vci_pct": 35.0,
                    "modis_missing_pct": 42.0 if d == "2015-08-11" else 5.0,
                    "sar_failover_active": d == "2015-08-11",
                    "oni_t": 1.2,
                })
        df = pd.DataFrame(rows).set_index(["date", "taluka_id"])
        df.to_parquet(parquet_path)
    with TestClient(app) as c:
        yield c


def test_health_and_6_endpoints(client: TestClient):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    for d in ("2015-08-11", "2018-10-11", "2020-08-11", "2023-07-11"):
        t0 = time.perf_counter()
        r_map = client.get(f"/api/v1/map-state?date={d}&horizon=flash_20d")
        dt_map = (time.perf_counter() - t0) * 1000
        assert r_map.status_code == 200
        assert r_map.json()["count"] == 76
        assert dt_map < 300

        t0 = time.perf_counter()
        r_exp = client.get(f"/api/v1/taluka/MH_BID_01/explain?date={d}&horizon=flash_20d")
        dt_exp = (time.perf_counter() - t0) * 1000
        assert r_exp.status_code == 200
        assert dt_exp < 300

        t0 = time.perf_counter()
        r_sim = client.post(
            "/api/v1/simulate-what-if",
            json={"date": d, "horizon": "flash_20d", "rain_delta_pct": -30.0, "temp_delta_c": 2.0},
        )
        dt_sim = (time.perf_counter() - t0) * 1000
        assert r_sim.status_code == 200
        assert dt_sim < 1000

        t0 = time.perf_counter()
        r_opt = client.post(
            "/api/v1/optimize-dispatch",
            json={
                "date": d,
                "horizon": "flash_20d",
                "n_tankers": 120,
                "budget_lakhs": 500.0,
                "reservoir_storage_pct": {"Jayakwadi": 38.0, "Manjara": 12.0},
            },
        )
        dt_opt = (time.perf_counter() - t0) * 1000
        assert r_opt.status_code == 200
        assert dt_opt < 1000

    r_val = client.get("/api/v1/validation-summary")
    assert r_val.status_code == 200

    r_csv = client.get("/api/v1/export-briefing?date=2018-10-11&horizon=flash_20d&lang=mr&fmt=csv")
    assert r_csv.status_code == 200
    assert r_csv.content.startswith(b"\xef\xbb\xbf")

    r_html = client.get("/api/v1/export-briefing?date=2018-10-11&horizon=flash_20d&lang=mr&fmt=html")
    assert r_html.status_code == 200
    assert "प्रोजेक्ट कायरोस" in r_html.text


def test_error_resilience(client: TestClient):
    assert client.get("/api/v1/map-state?date=1900-01-01&horizon=flash_20d").status_code == 400
    assert client.get("/api/v1/taluka/NOPE/explain?date=2018-10-11&horizon=flash_20d").status_code == 404
    assert client.post(
        "/api/v1/simulate-what-if",
        json={"date": "2018-10-11", "horizon": "flash_20d", "rain_delta_pct": -99.0, "temp_delta_c": 1.0},
    ).status_code == 422
