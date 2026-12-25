import os
_LAT_MULT = float(os.getenv("KAIROS_LATENCY_MULT", "1.0"))
"""
PROJECT KAIROS v3.1 — Part 9: Airplane-Mode Stress Testing & Error Resilience

Run with Wi-Fi/Ethernet physically disconnected:
    pytest tests/test_airplane_mode.py -v

Hits all 6 endpoints across the 4 key demo dates and asserts the p95
latency budgets from the playbook, plus graceful-error behavior.
"""

import time
import statistics
import pytest
from fastapi.testclient import TestClient

from backend.main import app  # adjust import path to your package layout

client = TestClient(app)

DEMO_DATES = ["2015-08-15", "2018-10-10", "2020-08-20", "2023-07-25"]
HORIZONS = ["flash_20d", "seasonal_1m", "seasonal_3m"]
N_REPEATS = 20  # per (endpoint, date) combo, for a meaningful p95

LATENCY_BUDGETS_MS = {
    "map-state": 30,
    "explain": 40,
    "simulate-what-if": 60,
    "optimize-dispatch": 400,
}


def _timed_get(url: str, params: dict):
    start = time.perf_counter()
    resp = client.get(url, params=params)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return resp, elapsed_ms


def _timed_post(url: str, json_body: dict):
    start = time.perf_counter()
    resp = client.post(url, json=json_body)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return resp, elapsed_ms


def _budget_ms(key: str) -> float:
    mult = float(os.getenv("KAIROS_LATENCY_MULT", "1.0"))
    return LATENCY_BUDGETS_MS[key] * mult

def _p95(samples):
    samples_sorted = sorted(samples)
    idx = int(round(0.95 * (len(samples_sorted) - 1)))
    return samples_sorted[idx]


# ---------------------------------------------------------------------
# 1. /health
# ---------------------------------------------------------------------
def test_health_endpoint():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["offline_mode"] is True
    assert body["loaded_talukas"] == 76
    assert "boot_time_ms" in body
    assert body["boot_time_ms"] < 3000


# ---------------------------------------------------------------------
# 2. /map-state  (< 30 ms p95)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("date", DEMO_DATES)
def test_map_state_latency_and_schema(date):
    latencies = []
    for _ in range(N_REPEATS):
        resp, ms = _timed_get("/api/v1/map-state", {"date": date, "horizon": "flash_20d"})
        assert resp.status_code == 200
        latencies.append(ms)

    body = resp.json()
    assert isinstance(body, dict) and body.get("count") == 76 and isinstance(body.get("talukas"), list) and len(body["talukas"]) == 76
    sample = body["talukas"][0]
    for field in ["spi_1m", "spei_1m", "sma_z", "vpd_z", "vci_pct",
                      "prob_mod", "prob_sev", "severity", "modis_missing_pct"]:
            assert field in sample

    p95 = _p95(latencies)
    assert p95 < _budget_ms("map-state"), (
        f"/map-state p95={p95:.2f}ms exceeds {_budget_ms('map-state')}ms budget on {date}"
    )


# ---------------------------------------------------------------------
# 3. /taluka/{id}/explain  (< 40 ms p95)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("date", DEMO_DATES)
def test_explain_latency_and_schema(date):
    state_resp, _ = _timed_get("/api/v1/map-state", {"date": date, "horizon": "flash_20d"})
    assert state_resp.status_code == 200
    taluka_id = state_resp.json()["talukas"][0]["taluka_id"]
    latencies = []
    for _ in range(N_REPEATS):
        resp, ms = _timed_get(
            f"/api/v1/taluka/{taluka_id}/explain", {"date": date, "horizon": "flash_20d"}
        )
        assert resp.status_code == 200
        latencies.append(ms)

    body = resp.json()
    assert isinstance(body.get("drivers"), dict)
    assert {"canopy", "heat_vpd", "ocean", "rain_dryspell", "soil_memory"}.issubset(body["drivers"].keys())

    p95 = _p95(latencies)
    assert p95 < _budget_ms("explain"), (
        f"/explain p95={p95:.2f}ms exceeds budget on {date}"
    )

# ---------------------------------------------------------------------
# 4. /simulate-what-if  (< 60 ms p95)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("date", DEMO_DATES)
def test_simulate_what_if_latency(date):
    payload = {
        "date": date,
        "horizon": "flash_20d",
        "rain_delta_pct": -30,
        "temp_delta_c": 2.0,
    }
    latencies = []
    for _ in range(N_REPEATS):
        resp, ms = _timed_post("/api/v1/simulate-what-if", payload)
        assert resp.status_code == 200
        latencies.append(ms)

    body = resp.json()
    assert "baseline_counts" in body
    assert "shocked_counts" in body
    assert "flipped" in body

    p95 = _p95(latencies)
    assert p95 < _budget_ms("simulate-what-if"), (
        f"/simulate-what-if p95={p95:.2f}ms exceeds budget on {date}"
    )


# ---------------------------------------------------------------------
# 5. /optimize-dispatch  (< 400 ms p95)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("date", DEMO_DATES)
def test_optimize_dispatch_latency(date):
    payload = {
        "date": date,
        "horizon": "flash_20d",
        "n_tankers": 50,
        "budget_lakhs": 100.0,
        "reservoir_storage_pct": {"jayakwadi": 35.0, "manjara": 20.0},
    }
    latencies = []
    for _ in range(min(N_REPEATS, 10)):  # fewer repeats, MILP solve is heavier
        resp, ms = _timed_post("/api/v1/optimize-dispatch", payload)
        assert resp.status_code == 200
        latencies.append(ms)

    body = resp.json()
    assert "routes" in body
    assert "baseline" in body and "gain_pct" in body

    p95 = _p95(latencies)
    assert p95 < _budget_ms("optimize-dispatch"), (
        f"/optimize-dispatch p95={p95:.2f}ms exceeds budget on {date}"
    )


# ---------------------------------------------------------------------
# 6. /export-briefing  (EN + MR, CSV + HTML)
# ---------------------------------------------------------------------
@pytest.mark.parametrize("lang", ["en", "mr"])
@pytest.mark.parametrize("fmt", ["csv", "html"])
def test_export_briefing(lang, fmt):
    resp = client.get(
        "/api/v1/export-briefing",
        params={"date": "2018-10-10", "horizon": "seasonal_1m", "lang": lang, "format": fmt},
    )
    assert resp.status_code == 200
    if fmt == "csv":
        assert resp.headers["content-type"].startswith("text/csv")
        assert resp.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel/Marathi
    else:
        assert "text/html" in resp.headers["content-type"]
        if lang == "mr":
            assert "निर्णय-समर्थन" in resp.text or "DDMA" in resp.text  # loose sanity check


# ---------------------------------------------------------------------
# 7. Graceful error handling — never an unhandled 500 during live judging
# ---------------------------------------------------------------------
def test_invalid_taluka_id_returns_422_or_400():
    resp = client.get(
        "/api/v1/taluka/NOT_A_REAL_TALUKA/explain",
        params={"date": "2018-10-10", "horizon": "flash_20d"},
    )
    assert resp.status_code in (400, 404, 422)


def test_out_of_range_date_returns_422_or_400():
    resp = client.get("/api/v1/map-state", params={"date": "1950-01-01", "horizon": "flash_20d"})
    assert resp.status_code in (400, 404, 422)


def test_malformed_slider_input_returns_422():
    payload = {
        "date": "2018-10-10",
        "horizon": "flash_20d",
        "rain_delta_pct": 9999,  # out of Field(ge=-60, le=60)
        "temp_delta_c": 2.0,
    }
    resp = client.post("/api/v1/simulate-what-if", json=payload)
    assert resp.status_code == 422


def test_no_unhandled_500_on_fuzzed_bad_horizon():
    resp = client.get("/api/v1/map-state", params={"date": "2018-10-10", "horizon": "not_a_horizon"})
    assert resp.status_code != 500
    assert resp.status_code in (400, 404, 422)