"""KAIROS operational data-readiness audit.

This module checks data structure and provenance. It does not modify datasets,
generate forecasts, or change MILP dispatch behaviour.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EXPECTED_TALUKAS = 76
EXPECTED_RESERVOIRS = 6
EXPECTED_START_YEAR = 1981
EXPECTED_END_YEAR = 2024
EXPECTED_DEKADS_PER_YEAR = 36
SAR_COVERAGE_WARNING_THRESHOLD_PCT = 80.0  # Monitoring threshold, not a scientific validity cutoff.

CORE_CLIMATE_COLUMNS = [
    "rain_mm",
    "dry_days",
    "max_dry_spell_days",
    "tmean_c",
    "tmax_c",
    "td_c",
    "pet_mm",
    "sm_rz_m3m3",
    "oni_nino34",
    "iod_dmi",
]


def _check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    detail: str,
) -> None:
    checks.append({
        "name": name,
        "status": status,
        "detail": detail,
    })


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def audit_operational_data(repo_root: str | Path) -> dict[str, Any]:
    """Audit the repository's available operational data."""

    root = Path(repo_root).resolve()
    data = root / "data"
    processed = data / "processed"
    raw = data / "raw"
    checks: list[dict[str, Any]] = []

    # ---------------------------------------------------------
    # 1. Static taluka metadata and provenance
    # ---------------------------------------------------------
    metadata_path = processed / "taluka_static_metadata.csv"
    provenance_path = processed / "taluka_static_metadata_meta.json"

    metadata: pd.DataFrame | None = None

    if not metadata_path.exists():
        _check(checks, "taluka_metadata", "FAIL",
               f"Missing file: {metadata_path.relative_to(root)}")
    else:
        try:
            metadata = pd.read_csv(metadata_path)
            required = {
                "taluka_id", "taluka_name", "district_name",
                "area_km2", "cropland_km2", "cropland_pct",
                "population_total", "centroid_lat", "centroid_lon",
            }
            missing_columns = sorted(required - set(metadata.columns))

            if missing_columns:
                _check(checks, "taluka_metadata_schema", "FAIL",
                       f"Missing columns: {missing_columns}")
            else:
                unique_ids = metadata["taluka_id"].nunique(dropna=True)
                duplicate_count = int(metadata["taluka_id"].duplicated().sum())

                if (
                    len(metadata) != EXPECTED_TALUKAS
                    or unique_ids != EXPECTED_TALUKAS
                    or duplicate_count > 0
                    or metadata["taluka_id"].isna().any()
                ):
                    _check(
                        checks,
                        "taluka_coverage",
                        "FAIL",
                        f"Rows={len(metadata)}, unique IDs={unique_ids}, "
                        f"duplicate IDs={duplicate_count}; expected "
                        f"{EXPECTED_TALUKAS} unique talukas.",
                    )
                else:
                    _check(checks, "taluka_coverage", "PASS",
                           f"{EXPECTED_TALUKAS} unique taluka records.")

                numeric_cols = [
                    "area_km2", "cropland_km2", "cropland_pct",
                    "population_total", "centroid_lat", "centroid_lon",
                ]
                numeric_values = {
                    column: pd.to_numeric(metadata[column], errors="coerce")
                    for column in numeric_cols
                }
                numeric_ok = all(
                    not values.isna().any() and np.isfinite(values).all()
                    for values in numeric_values.values()
                )

                if not numeric_ok:
                    _check(checks, "taluka_numeric_values", "FAIL",
                           "Missing, non-numeric or non-finite metadata values.")
                elif (
                    (numeric_values["area_km2"] <= 0).any()
                    or (numeric_values["cropland_km2"] < 0).any()
                    or (numeric_values["population_total"] < 0).any()
                ):
                    _check(checks, "taluka_numeric_values", "FAIL",
                           "Invalid area, cropland or population values.")
                else:
                    _check(checks, "taluka_numeric_values", "PASS",
                           "Metadata numeric fields are finite and non-negative.")

        except Exception as exc:
            _check(checks, "taluka_metadata", "FAIL",
                   f"Could not read or validate metadata: {exc}")

    if provenance_path.exists():
        try:
            provenance = _read_json(provenance_path)
            note = str(provenance.get("_meta", {}).get("note", ""))
            standins = provenance.get("_meta", {}).get("standin_columns", [])

            if "placeholder" in note.lower() or standins:
                _check(
                    checks,
                    "static_data_provenance",
                    "WARNING",
                    "Population/cropland metadata is explicitly marked as "
                    "placeholder or stand-in data. Do not treat it as "
                    "verified rural population or verified rainfed cropland.",
                )
            else:
                _check(
                    checks,
                    "static_data_provenance",
                    "WARNING",
                    "A provenance file exists, but source, date and "
                    "methodology still require independent verification.",
                )
        except Exception as exc:
            _check(checks, "static_data_provenance", "FAIL",
                   f"Could not parse provenance file: {exc}")
    else:
        _check(checks, "static_data_provenance", "WARNING",
               "No static metadata provenance file found.")

    # ---------------------------------------------------------
    # 2. Historical climate panel
    # ---------------------------------------------------------
    master_path = processed / "kairos_raw_dekadal.parquet"

    if not master_path.exists():
        _check(checks, "historical_climate_panel", "WARNING",
               "Master Parquet is not present; historical panel not inspected.")
    else:
        try:
            panel = pd.read_parquet(master_path)
            required = {
                "taluka_id", "year", "month", "dekad",
                *CORE_CLIMATE_COLUMNS,
                "ndvi_cropland", "sar_rvi_cropland",
            }
            missing = sorted(required - set(panel.columns))

            if missing:
                _check(checks, "historical_climate_schema", "FAIL",
                       f"Missing columns: {missing}")
            else:
                years = sorted(panel["year"].dropna().astype(int).unique())
                talukas = panel["taluka_id"].nunique()
                expected_years = list(
                    range(EXPECTED_START_YEAR, EXPECTED_END_YEAR + 1)
                )
                expected_rows = (
                    EXPECTED_TALUKAS
                    * len(expected_years)
                    * EXPECTED_DEKADS_PER_YEAR
                )

                if (
                    len(panel) != expected_rows
                    or talukas != EXPECTED_TALUKAS
                    or years != expected_years
                    or panel.duplicated(
                        ["taluka_id", "year", "month", "dekad"]
                    ).any()
                ):
                    _check(
                        checks,
                        "historical_climate_coverage",
                        "FAIL",
                        f"Rows={len(panel)}, talukas={talukas}, "
                        f"year range={years[:1]}–{years[-1:]}; "
                        f"expected {expected_rows} rows, 76 talukas, "
                        "1981–2024 and unique taluka/year/month/dekad keys.",
                    )
                else:
                    _check(
                        checks,
                        "historical_climate_coverage",
                        "PASS",
                        f"{len(panel):,} rows; 76 talukas; "
                        "1981–2024; 36 dekads per year.",
                    )

                missing_core = {
                    col: int(panel[col].isna().sum())
                    for col in CORE_CLIMATE_COLUMNS
                    if panel[col].isna().any()
                }
                if missing_core:
                    _check(checks, "historical_core_completeness", "FAIL",
                           f"Missing core climate values: {missing_core}")
                else:
                    _check(checks, "historical_core_completeness", "PASS",
                           "All required historical climate fields are complete.")

                # Sensor-specific coverage checks: absence before the
                # sensor's coverage window is expected, not a failure.
                pre_2002 = panel[panel["year"] < 2002]
                ndvi_leak = int(pre_2002["ndvi_cropland"].notna().sum())
                if ndvi_leak:
                    _check(checks, "ndvi_temporal_boundary", "FAIL",
                           f"{ndvi_leak} NDVI values occur before 2002.")
                else:
                    _check(checks, "ndvi_temporal_boundary", "PASS",
                           "No NDVI values occur before 2002.")

                pre_2015 = panel[panel["year"] < 2015]
                sar_leak = int(pre_2015["sar_rvi_cropland"].notna().sum())
                if sar_leak:
                    _check(checks, "sar_temporal_boundary", "FAIL",
                           f"{sar_leak} SAR values occur before 2015.")
                else:
                    _check(checks, "sar_temporal_boundary", "PASS",
                           "No SAR values occur before 2015.")

                # Quantify coverage inside each sensor's valid time window.
                ndvi_window = panel[panel["year"] >= 2002]
                ndvi_present = int(ndvi_window["ndvi_cropland"].notna().sum())
                ndvi_expected = len(ndvi_window)
                ndvi_pct = (
                    100.0 * ndvi_present / ndvi_expected
                    if ndvi_expected else 0.0
                )
                _check(
                    checks,
                    "ndvi_post_launch_coverage",
                    "PASS" if ndvi_present else "WARNING",
                    f"{ndvi_present:,}/{ndvi_expected:,} expected records "
                    f"have NDVI ({ndvi_pct:.1f}% coverage, 2002 onward).",
                )

                sar_window = panel[panel["year"] >= 2015]
                sar_present = int(sar_window["sar_rvi_cropland"].notna().sum())
                sar_expected = len(sar_window)
                sar_pct = (
                    100.0 * sar_present / sar_expected
                    if sar_expected else 0.0
                )
                _check(
                    checks,
                    "sar_post_launch_coverage",
                    "PASS" if sar_present else "WARNING",
                    f"{sar_present:,}/{sar_expected:,} expected records "
                    f"have SAR ({sar_pct:.1f}% coverage, 2015 onward).",
                )

                # Monitoring thresholds identify uneven SAR availability.
                # These are warnings, not scientific validity cutoffs.
                sar_annual = sar_window.groupby("year")["sar_rvi_cropland"].agg(
                    available="count", expected="size"
                )
                sar_annual["coverage_pct"] = (
                    100.0 * sar_annual["available"] / sar_annual["expected"]
                )
                low_years = sar_annual[
                    sar_annual["coverage_pct"] < SAR_COVERAGE_WARNING_THRESHOLD_PCT
                ]

                if low_years.empty:
                    _check(
                        checks, "sar_annual_coverage", "PASS",
                        "All years from 2015 onward meet the 80% SAR "
                        "coverage monitoring threshold.",
                    )
                else:
                    details = ", ".join(
                        f"{int(year)}: {row.coverage_pct:.1f}%"
                        for year, row in low_years.iterrows()
                    )
                    _check(
                        checks, "sar_annual_coverage", "WARNING",
                        f"Years below the 80% SAR coverage monitoring "
                        f"threshold: {details}.",
                    )

                sar_taluka = sar_window.groupby("taluka_id")[
                    "sar_rvi_cropland"
                ].agg(available="count", expected="size")
                sar_taluka["coverage_pct"] = (
                    100.0 * sar_taluka["available"] / sar_taluka["expected"]
                )
                low_talukas = sar_taluka[
                    sar_taluka["coverage_pct"] < SAR_COVERAGE_WARNING_THRESHOLD_PCT
                ]

                if low_talukas.empty:
                    _check(
                        checks, "sar_taluka_coverage", "PASS",
                        "All talukas meet the 80% SAR coverage monitoring "
                        "threshold from 2015 onward.",
                    )
                else:
                    details = ", ".join(
                        f"{taluka_id}: {row.coverage_pct:.1f}%"
                        for taluka_id, row in low_talukas.sort_values(
                            "coverage_pct"
                        ).iterrows()
                    )
                    _check(
                        checks, "sar_taluka_coverage", "WARNING",
                        f"Talukas below the 80% SAR coverage monitoring "
                        f"threshold: {details}.",
                    )

                _check(
                    checks,
                    "historical_vs_forecast",
                    "WARNING",
                    "The Parquet is a historical dekadal panel ending in "
                    "2024. Historical observations are not a live or "
                    "forward-looking drought forecast.",
                )

        except Exception as exc:
            _check(checks, "historical_climate_panel", "FAIL",
                   f"Could not read or validate Parquet: {exc}")

    # ---------------------------------------------------------
    # 3. Reservoir catalog and storage freshness
    # ---------------------------------------------------------
    reservoir_path = processed / "reservoirs_marathwada.json"

    if not reservoir_path.exists():
        _check(checks, "reservoir_catalog", "FAIL",
               "Reservoir catalog is missing.")
    else:
        try:
            catalog = _read_json(reservoir_path)
            reservoirs = catalog.get("reservoirs", [])

            ids = [r.get("reservoir_id") for r in reservoirs]
            capacities = [
                r.get("designed_live_storage_mcm") for r in reservoirs
            ]

            if (
                len(reservoirs) != EXPECTED_RESERVOIRS
                or len(set(ids)) != EXPECTED_RESERVOIRS
                or any(not isinstance(v, (int, float)) or
                       not np.isfinite(v) or v <= 0 for v in capacities)
            ):
                _check(checks, "reservoir_catalog", "FAIL",
                       "Expected six unique reservoirs with positive finite "
                       "design live-storage capacities.")
            else:
                _check(checks, "reservoir_catalog", "PASS",
                       "Six unique reservoirs with positive design capacities.")

            storage_fields = (
                "current_live_storage_mcm",
                "current_gross_storage_mcm",
            )
            date_fields = ("observation_date", "last_updated")

            usable_observation_records = 0
            for reservoir in reservoirs:
                storage_value = next(
                    (
                        reservoir.get(field)
                        for field in storage_fields
                        if reservoir.get(field) is not None
                    ),
                    None,
                )
                observation_value = next(
                    (
                        reservoir.get(field)
                        for field in date_fields
                        if reservoir.get(field) is not None
                    ),
                    None,
                )

                valid_storage = (
                    isinstance(storage_value, (int, float))
                    and np.isfinite(storage_value)
                    and storage_value >= 0
                )
                valid_date = False
                if observation_value is not None:
                    try:
                        valid_date = not pd.isna(
                            pd.to_datetime(observation_value, errors="raise")
                        )
                    except (TypeError, ValueError, OverflowError):
                        valid_date = False

                if valid_storage and valid_date:
                    usable_observation_records += 1

            _check(
                checks,
                "current_reservoir_storage",
                "WARNING",
                f"{usable_observation_records}/{len(reservoirs)} reservoir "
                "records have a non-null, non-negative storage value and a "
                "parseable observation date. Source verification and "
                "freshness still require validation before operational use.",
            )

            historical_count = 0
            for reservoir in reservoirs:
                presets = reservoir.get("historical_crisis_presets", {})
                for snapshot in presets.values():
                    if (
                        snapshot.get("live_storage_pct") is not None
                        and snapshot.get("source_status") == "VERIFIED"
                    ):
                        historical_count += 1

            _check(
                checks,
                "historical_reservoir_snapshots",
                "WARNING",
                f"{historical_count} historical snapshots are marked VERIFIED; "
                "they are not current storage observations.",
            )

        except Exception as exc:
            _check(checks, "reservoir_catalog", "FAIL",
                   f"Could not read or validate reservoir catalog: {exc}")

    # ---------------------------------------------------------
    # 4. Road matrix structural check
    # ---------------------------------------------------------
    road_path = processed / "reservoir_road_matrix.csv"

    if road_path.exists():
        try:
            roads = pd.read_csv(road_path)
            required = {
                "reservoir_id", "taluka_id", "distance_km",
            }
            if required - set(roads.columns):
                _check(checks, "road_matrix", "FAIL",
                       f"Missing columns: {sorted(required - set(roads.columns))}")
            elif (
                roads.duplicated(["reservoir_id", "taluka_id"]).any()
                or len(roads) != EXPECTED_RESERVOIRS * EXPECTED_TALUKAS
                or roads["reservoir_id"].nunique(dropna=True) != EXPECTED_RESERVOIRS
                or roads["taluka_id"].nunique(dropna=True) != EXPECTED_TALUKAS
                or roads["reservoir_id"].isna().any()
                or roads["taluka_id"].isna().any()
                or (
                    metadata is not None
                    and "taluka_id" in metadata.columns
                    and set(roads["taluka_id"].astype(str))
                    != set(metadata["taluka_id"].astype(str))
                )
                or roads["distance_km"].isna().any()
                or not np.isfinite(
                    pd.to_numeric(roads["distance_km"], errors="coerce")
                ).all()
                or (
                    pd.to_numeric(roads["distance_km"], errors="coerce") <= 0
                ).any()
            ):
                _check(checks, "road_matrix", "FAIL",
                       "Road matrix has duplicate, missing, non-finite or "
                       "non-positive distance records, or unexpected row count.")
            else:
                _check(checks, "road_matrix", "PASS",
                       "456 unique reservoir–taluka pairs with positive distances.")
        except Exception as exc:
            _check(checks, "road_matrix", "FAIL",
                   f"Could not read road matrix: {exc}")
    else:
        _check(checks, "road_matrix", "WARNING",
               "Reservoir road matrix is missing.")

    # ---------------------------------------------------------
    # 5. Operational forecast and synthetic input readiness
    # ---------------------------------------------------------
    forecast_files = [
        p for p in data.rglob("*")
        if p.is_file() and "forecast" in p.name.lower()
    ]

    if forecast_files:
        _check(checks, "forecast_input_files", "WARNING",
               f"Forecast-named files found ({len(forecast_files)}); "
               "their forecast horizon, issue time, units and provenance "
               "still require validation.")
    else:
        _check(checks, "forecast_input_files", "WARNING",
               "No forecast-named data files found under data/. "
               "Historical climate data does not replace forecast inputs.")

    _check(
        checks,
        "synthetic_optimizer_inputs",
        "WARNING",
        "The current dispatch workflow has documented synthetic/stand-in "
        "demand and drought-probability inputs. Do not present these as "
        "verified operational demand or forecast probabilities.",
    )

    # ---------------------------------------------------------
    # 6. Overall readiness
    # ---------------------------------------------------------
    fail_count = sum(c["status"] == "FAIL" for c in checks)
    warning_count = sum(c["status"] == "WARNING" for c in checks)
    pass_count = sum(c["status"] == "PASS" for c in checks)

    if fail_count:
        readiness = "FAIL"
    elif warning_count:
        readiness = "NOT_READY"
    else:
        readiness = "READY"

    return {
        "project": "KAIROS",
        "audit_version": "1.0.0",
        "readiness": readiness,
        "summary": {
            "pass": pass_count,
            "warning": warning_count,
            "fail": fail_count,
            "check_count": len(checks),
        },
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit KAIROS operational data readiness."
    )
    parser.add_argument(
        "--repo-root",
        default=Path(__file__).resolve().parents[1],
        help="KAIROS repository root.",
    )
    parser.add_argument(
        "--output",
        default="reports/operational_data_audit.json",
        help="JSON report path, relative to repository root unless absolute.",
    )
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    report = audit_operational_data(root)

    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"KAIROS operational data readiness: {report['readiness']}")
    print(
        "Checks: "
        f"{report['summary']['pass']} PASS, "
        f"{report['summary']['warning']} WARNING, "
        f"{report['summary']['fail']} FAIL"
    )
    for item in report["checks"]:
        print(f"[{item['status']}] {item['name']}: {item['detail']}")
    print(f"\nJSON report: {output}")

    return 1 if report["readiness"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
