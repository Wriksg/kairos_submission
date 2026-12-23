import json

import pandas as pd

from backend.operational_data_audit import audit_operational_data


def _make_repository(root, duplicate_taluka=False):
    processed = root / "data" / "processed"
    raw = root / "data" / "raw"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)

    metadata = pd.DataFrame({
        "taluka_id": [f"T{i:02d}" for i in range(76)],
        "taluka_name": [f"Taluka {i}" for i in range(76)],
        "district_name": ["District"] * 76,
        "area_km2": [100.0] * 76,
        "cropland_km2": [60.0] * 76,
        "cropland_pct": [60.0] * 76,
        "population_total": [10000] * 76,
        "centroid_lat": [19.0] * 76,
        "centroid_lon": [76.0] * 76,
    })

    if duplicate_taluka:
        metadata.loc[75, "taluka_id"] = metadata.loc[0, "taluka_id"]

    metadata.to_csv(processed / "taluka_static_metadata.csv", index=False)

    (processed / "taluka_static_metadata_meta.json").write_text(
        json.dumps({
            "_meta": {
                "note": "Population/cropland are placeholder estimates.",
                "standin_columns": [
                    "rural_population_STANDIN",
                    "rainfed_cropland_km2_STANDIN",
                ],
            }
        }),
        encoding="utf-8",
    )

    reservoirs = []
    for i in range(6):
        reservoirs.append({
            "reservoir_id": f"RES_{i}",
            "designed_live_storage_mcm": 100.0,
            "historical_crisis_presets": {
                "aug_2020": {
                    "live_storage_pct": 50,
                    "source_status": "VERIFIED",
                }
            },
        })

    (processed / "reservoirs_marathwada.json").write_text(
        json.dumps({"reservoirs": reservoirs}),
        encoding="utf-8",
    )

    roads = pd.DataFrame([
        {
            "reservoir_id": f"RES_{r}",
            "taluka_id": f"T{t:02d}",
            "distance_km": 10.0 + r + t,
        }
        for r in range(6)
        for t in range(76)
    ])
    roads.to_csv(processed / "reservoir_road_matrix.csv", index=False)


def test_audit_reports_not_ready_when_operational_inputs_are_unverified(tmp_path):
    _make_repository(tmp_path)

    report = audit_operational_data(tmp_path)

    assert report["readiness"] == "NOT_READY"
    assert report["summary"]["fail"] == 0

    statuses = {item["name"]: item["status"] for item in report["checks"]}
    assert statuses["taluka_coverage"] == "PASS"
    assert statuses["road_matrix"] == "PASS"
    assert statuses["static_data_provenance"] == "WARNING"
    assert statuses["current_reservoir_storage"] == "WARNING"
    assert statuses["forecast_input_files"] == "WARNING"


def test_audit_fails_on_duplicate_taluka_ids(tmp_path):
    _make_repository(tmp_path, duplicate_taluka=True)

    report = audit_operational_data(tmp_path)

    assert report["readiness"] == "FAIL"
    assert any(
        item["name"] == "taluka_coverage" and item["status"] == "FAIL"
        for item in report["checks"]
    )


def test_audit_does_not_treat_historical_snapshots_as_current_storage(tmp_path):
    _make_repository(tmp_path)

    report = audit_operational_data(tmp_path)

    current = next(
        item for item in report["checks"]
        if item["name"] == "current_reservoir_storage"
    )
    historical = next(
        item for item in report["checks"]
        if item["name"] == "historical_reservoir_snapshots"
    )

    assert current["status"] == "WARNING"
    assert "0/6 reservoir records" in current["detail"]
    assert historical["status"] == "WARNING"
    assert "not current storage observations" in historical["detail"]


def test_audit_validates_numeric_strings_without_type_error(tmp_path):
    _make_repository(tmp_path)

    metadata_path = (
        tmp_path / "data" / "processed" / "taluka_static_metadata.csv"
    )
    metadata = pd.read_csv(metadata_path, dtype=str)
    metadata.to_csv(metadata_path, index=False)

    report = audit_operational_data(tmp_path)

    numeric = next(
        item for item in report["checks"]
        if item["name"] == "taluka_numeric_values"
    )
    assert numeric["status"] == "PASS"


def test_audit_fails_when_road_matrix_has_unknown_taluka_id(tmp_path):
    _make_repository(tmp_path)

    road_path = (
        tmp_path / "data" / "processed" / "reservoir_road_matrix.csv"
    )
    roads = pd.read_csv(road_path)
    roads.loc[0, "taluka_id"] = "UNKNOWN_TALUKA"
    roads.to_csv(road_path, index=False)

    report = audit_operational_data(tmp_path)

    road_check = next(
        item for item in report["checks"]
        if item["name"] == "road_matrix"
    )
    assert road_check["status"] == "FAIL"


def test_audit_reports_sensor_coverage_checks(tmp_path):
    _make_repository(tmp_path)

    report = audit_operational_data(tmp_path)
    names = {item["name"] for item in report["checks"]}

    # The fixture has no Parquet panel, so coverage checks are not expected.
    assert "ndvi_post_launch_coverage" not in names
    assert "sar_post_launch_coverage" not in names


def test_audit_warns_for_low_annual_and_taluka_sar_coverage(tmp_path):
    import numpy as np

    _make_repository(tmp_path)

    talukas = [f"T{i:02d}" for i in range(76)]
    years = list(range(1981, 2025))
    periods = [
        (month, dekad)
        for month in range(1, 13)
        for dekad in (1, 2, 3)
    ]

    rows = [
        (taluka, year, month, dekad)
        for taluka in talukas
        for year in years
        for month, dekad in periods
    ]
    panel = pd.DataFrame(
        rows, columns=["taluka_id", "year", "month", "dekad"]
    )

    core = [
        "rain_mm", "dry_days", "max_dry_spell_days", "tmean_c",
        "tmax_c", "td_c", "pet_mm", "sm_rz_m3m3",
        "oni_nino34", "iod_dmi",
    ]
    for column in core:
        panel[column] = 1.0

    panel["ndvi_cropland"] = np.where(
        panel["year"] >= 2002, 1.0, np.nan
    )
    panel["sar_rvi_cropland"] = np.nan

    # Complete coverage from 2017, except T00.
    for year in range(2017, 2025):
        mask = panel["year"] == year
        panel.loc[mask, "sar_rvi_cropland"] = 1.0

    panel.loc[
        (panel["taluka_id"] == "T00") & (panel["year"] >= 2017),
        "sar_rvi_cropland",
    ] = np.nan

    # Sparse observations in the first two SAR years.
    for year, count in ((2015, 100), (2016, 2000)):
        indices = panel.index[panel["year"] == year][:count]
        panel.loc[indices, "sar_rvi_cropland"] = 1.0

    panel_path = (
        tmp_path / "data" / "processed" / "kairos_raw_dekadal.parquet"
    )
    panel.to_parquet(panel_path, index=False)

    report = audit_operational_data(tmp_path)
    checks = {item["name"]: item for item in report["checks"]}

    assert checks["sar_annual_coverage"]["status"] == "WARNING"
    assert "2015" in checks["sar_annual_coverage"]["detail"]
    assert "2016" in checks["sar_annual_coverage"]["detail"]

    assert checks["sar_taluka_coverage"]["status"] == "WARNING"
    assert "T00" in checks["sar_taluka_coverage"]["detail"]
