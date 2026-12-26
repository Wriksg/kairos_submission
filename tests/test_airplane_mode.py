from __future__ import annotations

import os
import time
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def _latency_mult() -> float:
    raw = os.getenv("KAIROS_LATENCY_MULT", "1.0")
    return float(raw) if raw.strip() else 1.0


def _p95_ms(samples_ms: list[float]) -> float:
    return float(np.percentile(np.asarray(samples_ms, dtype=float), 95))


def test_airplane_mode_endpoints_and_latency():
    mult = _latency_mult()

    # Warm-up (excludes cold-start JIT/parquet/model load from steady-state p95)
    assert client.get("/api/v1/health").status_code == 200
    map_resp = client.get("/api/v1/map-state?date=2023-12-21&horizon=flash_20d")
    assert map_resp.status_code == 200
    payload = map_resp.json()
    sim_ids = payload.get("simulation", {}).get("taluka_ids", [])
    talukas = payload.get("talukas", [])
    if sim_ids:
        sample_taluka = str(sim_ids[0])
    elif talukas and isinstance(talukas[0], dict):
        sample_taluka = str(talukas[0].get("taluka_id") or talukas[0].get("code") or talukas[0].get("slug") or "MH_01")
    else:
        sample_taluka = str(talukas[0]) if talukas else "MH_01"

    shock_payload = {
        "date": "2023-12-21",
        "horizon": "flash_20d",
        "rain_delta_pct": -20.0,
        "temp_delta_c": 1.5,
    }
    assert client.post("/api/v1/simulate-what-if", json=shock_payload).status_code == 200

    sim_samples: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        r = client.post(
            "/api/v1/simulate-what-if",
            json=shock_payload,
        )
        sim_samples.append((time.perf_counter() - t0) * 1000.0)
        assert r.status_code == 200

    explain_resp = client.post(
        "/api/v1/explain",
        json={"taluka_id": sample_taluka, "horizon": "flash_20d", "base_year": 2023, "base_dekad": 36},
    )
    assert explain_resp.status_code in (200, 404)

    opt_resp = client.post(
        "/api/v1/optimize-dispatch",
        json={"date": "2023-12-21", "horizon": "flash_20d", "n_tankers": 120, "budget_lakhs": 500.0, "reservoir_storage_pct": {"Jayakwadi": 38.0, "Manjara": 12.0}},
    )
    assert opt_resp.status_code == 200
    assert "solver_status" in opt_resp.json()

    brief_resp = client.post(
        "/api/v1/export-briefing",
        json={"date": "2023-12-21", "horizon": "flash_20d", "n_tankers": 120, "budget_lakhs": 500.0, "reservoir_storage_pct": {"Jayakwadi": 38.0, "Manjara": 12.0}},
    )
    assert brief_resp.status_code == 200

    # Adjust budgets to match your repo's CI thresholds if different
    budget_ms = 250.0 * mult
    assert _p95_ms(sim_samples) <= budget_ms, f"simulate-what-if p95={_p95_ms(sim_samples):.1f}ms > {budget_ms:.1f}ms"
