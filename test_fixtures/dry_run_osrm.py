#!/usr/bin/env python3
"""
Dry-run test harness for scripts/build_osrm_road_matrix.py.
Writes strictly to test_fixtures/ and never touches data/processed/reservoir_road_matrix_v1_standin.csv.
"""

import csv
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_osrm_road_matrix as mod  # noqa: E402

FIXTURES_DIR = REPO_ROOT / "test_fixtures"
FAKE_TALUKAS_CSV = FIXTURES_DIR / "fake_talukas.csv"
OUT_CSV = FIXTURES_DIR / "dry_run_reservoir_road_matrix.csv"
OUT_GEOJSON = FIXTURES_DIR / "dry_run_reservoir_routes.geojson"
OUT_FAIL_LOG = FIXTURES_DIR / "dry_run_osrm_failures.log"
REAL_MATRIX_CSV = REPO_ROOT / "data/processed/reservoir_road_matrix_v1_standin.csv"


def main() -> None:
    assert FAKE_TALUKAS_CSV.is_file(), f"Missing {FAKE_TALUKAS_CSV}"
    real_matrix_mtime_before = (
        REAL_MATRIX_CSV.stat().st_mtime if REAL_MATRIX_CSV.is_file() else None
    )

    call_timestamps: list[float] = []
    attempt_counts: dict[tuple[float, float], int] = {}

    def fake_urlopen(req, timeout=15.0):
        call_timestamps.append(time.monotonic())
        url = req.full_url if hasattr(req, "full_url") else str(req)
        coords_part = url.split("/route/v1/driving/")[1].split("?")[0]
        _, dest_part = coords_part.split(";")
        dest_lon, dest_lat = (float(x) for x in dest_part.split(","))
        key = (dest_lat, dest_lon)
        attempt_counts[key] = attempt_counts.get(key, 0) + 1
        attempt = attempt_counts[key]

        if abs(dest_lat - 45.0) < 1e-6 and attempt < 3:
            raise TimeoutError(f"Simulated transient OSRM timeout on attempt {attempt}")

        if abs(dest_lat - (-25.0)) < 1e-6:
            raise RuntimeError(f"Simulated OSRM 503 / no route on attempt {attempt}")

        class FakeResponse:
            def getcode(self):
                return 200

            def read(self):
                return json.dumps(
                    {
                        "code": "Ok",
                        "routes": [
                            {
                                "distance": 123450.0,
                                "duration": 7200.0,
                                "geometry": {
                                    "type": "LineString",
                                    "coordinates": [
                                        [75.37, 19.48575],
                                        [dest_lon, dest_lat],
                                    ],
                                },
                            }
                        ],
                    }
                ).encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return FakeResponse()

    argv_backup = sys.argv[:]
    sys.argv = [
        "build_osrm_road_matrix.py",
        "--reservoirs",
        str(REPO_ROOT / "data/processed/reservoirs_marathwada.json"),
        "--talukas",
        str(FAKE_TALUKAS_CSV),
        "--fuel-rate-inr-per-km",
        "42.0",
        "--rate-limit-sec",
        "0.2",
        "--max-retries",
        "3",
        "--base-backoff-sec",
        "0.05",
        "--out-csv",
        str(OUT_CSV),
        "--out-geojson",
        str(OUT_GEOJSON),
        "--fail-log",
        str(OUT_FAIL_LOG),
    ]

    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            mod.main()
    finally:
        sys.argv = argv_backup

    # 1. Confirm rate limiting (~0.2s spacing) and retry backoff (~0.05s+)
    gaps = [
        call_timestamps[i] - call_timestamps[i - 1]
        for i in range(1, len(call_timestamps))
    ]
    rate_limited_gaps = [g for g in gaps if g >= 0.18]
    backoff_gaps = [g for g in gaps if g < 0.18]
    min_rate_gap = min(rate_limited_gaps) if rate_limited_gaps else 0.0
    min_backoff_gap = min(backoff_gaps) if backoff_gaps else 0.0
    print(
        f"[CHECK 1 - Rate Limit & Backoff] calls={len(call_timestamps)}, "
        f"rate_limited_gaps={len(rate_limited_gaps)} (min={min_rate_gap:.4f}s), "
        f"backoff_gaps={len(backoff_gaps)} (min={min_backoff_gap:.4f}s)"
    )
    assert len(rate_limited_gaps) >= 17, "Expected at least 17 inter-pair ~0.2s sleeps"
    assert min_rate_gap >= 0.18, f"Rate limit too fast: min interval {min_rate_gap:.4f}s"
    assert len(backoff_gaps) > 0 and min_backoff_gap >= 0.04, "Expected retry backoff sleep"

    # 2. Confirm retry/backoff triggered on simulated failures
    retried_keys = {k: v for k, v in attempt_counts.items() if v > 1}
    print(f"[CHECK 2 - Retries] Keys with retries: {retried_keys}")
    assert len(retried_keys) >= 2, "Expected retry attempts on simulated failures"

    # 3. Confirm CSV schema and null handling on failed rows
    assert OUT_CSV.is_file(), "Missing dry-run CSV output"
    with OUT_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "reservoir_id",
            "taluka_id",
            "road_distance_km",
            "drive_time_min",
            "round_trip_fuel_cost_inr",
        ], f"Unexpected CSV columns: {reader.fieldnames}"
        csv_rows = list(reader)

    assert len(csv_rows) == 18, f"Expected 18 rows, got {len(csv_rows)}"
    null_rows = [r for r in csv_rows if r["road_distance_km"] == "null"]
    ok_rows = [r for r in csv_rows if r["road_distance_km"] != "null"]
    print(f"[CHECK 3a - CSV Schema] rows={len(csv_rows)}, ok_rows={len(ok_rows)}, null_rows={len(null_rows)}")
    assert len(null_rows) == 6, f"Expected 6 null rows, got {len(null_rows)}"
    for r in null_rows:
        assert r["drive_time_min"] == "null" and r["round_trip_fuel_cost_inr"] == "null"
    for r in ok_rows:
        dist = float(r["road_distance_km"])
        expected_cost = round(2.0 * dist * 42.0, 2)
        assert float(r["round_trip_fuel_cost_inr"]) == expected_cost

    # 4. Confirm GeoJSON schema
    assert OUT_GEOJSON.is_file(), "Missing dry-run GeoJSON output"
    gj = json.loads(OUT_GEOJSON.read_text(encoding="utf-8"))
    assert gj.get("type") == "FeatureCollection"
    assert isinstance(gj.get("features"), list) and len(gj["features"]) == len(ok_rows)
    sample_feat = gj["features"][0]
    for prop in ["reservoir_id", "taluka_id", "road_distance_km", "drive_time_min", "round_trip_fuel_cost_inr"]:
        assert prop in sample_feat["properties"], f"Missing GeoJSON property {prop}"
    assert sample_feat["geometry"]["type"] == "LineString"
    print(f"[CHECK 3b - GeoJSON Schema] features={len(gj['features'])}, geometry={sample_feat['geometry']['type']}")

    # 5. Confirm failure log wrote failed calls
    assert OUT_FAIL_LOG.is_file(), "Missing dry-run failure log"
    fail_text = OUT_FAIL_LOG.read_text(encoding="utf-8").strip()
    fail_lines = [line for line in fail_text.splitlines() if "reservoir_id=" in line]
    print(f"[CHECK 4 - Failure Log] lines={len(fail_lines)} in {OUT_FAIL_LOG.name}")
    assert len(fail_lines) == 6, f"Expected 6 logged failure lines, got {len(fail_lines)}"

    # 6. Confirm real matrix CSV was untouched
    real_matrix_mtime_after = (
        REAL_MATRIX_CSV.stat().st_mtime if REAL_MATRIX_CSV.is_file() else None
    )
    assert real_matrix_mtime_before == real_matrix_mtime_after, "Real reservoir_road_matrix.csv was modified!"
    print("[CHECK 5 - Isolation] data/processed/reservoir_road_matrix_v1_standin.csv untouched.")
    print("DRY RUN PASSED.")


if __name__ == "__main__":
    main()
