#!/usr/bin/env python3
"""
Project Kairos v3.1 — Part 3: OSRM Road Distance, Drive Time & Polyline Builder.
Queries public OSRM for all 6 x 76 = 456 reservoir-taluka pairs.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RESERVOIRS_PATH = Path("data/processed/reservoirs_marathwada.json")
CANDIDATE_TALUKA_PATHS = [
    Path("data/processed/taluka_static_metadata.csv"),
    Path("data/raw/taluka_static_metadata.csv"),
    Path("data/taluka_static_metadata.csv"),
    Path("taluka_static_metadata.csv"),
]
DEFAULT_OUT_CSV = Path("data/processed/reservoir_road_matrix_v1_standin.csv")
DEFAULT_OUT_GEOJSON = Path("data/processed/reservoir_routes.geojson")
DEFAULT_FAIL_LOG = Path("data/processed/osrm_failures.log")
OSRM_BASE_URL = "http://router.project-osrm.org/route/v1/driving"


def resolve_taluka_csv(explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        print(
            f"STOPPING: Specified taluka metadata file not found: {p}\n"
            "Please place Arnab's taluka_static_metadata.csv (76 Taluka HQ coordinates) "
            "in the repo or pass --talukas <path>.",
            file=sys.stderr,
        )
        sys.exit(1)

    for candidate in CANDIDATE_TALUKA_PATHS:
        if candidate.is_file():
            return candidate

    searched = ", ".join(str(p) for p in CANDIDATE_TALUKA_PATHS)
    print(
        "STOPPING: Arnab's taluka_static_metadata.csv was not found in the repository.\n"
        f"Searched paths: {searched}\n"
        "No placeholder Taluka coordinates will be generated. Add the file and re-run.",
        file=sys.stderr,
    )
    sys.exit(1)


def detect_column(fieldnames: list[str], candidates: list[str], label: str) -> str:
    lower_map = {col.strip().lower(): col for col in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(
        f"Could not detect '{label}' column in taluka CSV. Available columns: {fieldnames}"
    )


def load_talukas(csv_path: Path) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(([line for line in open(csv_path, 'r', encoding='utf-8', newline='') if line.strip() and not line.lstrip().startswith('#')]))
        if not reader.fieldnames:
            raise ValueError(f"Empty or headerless CSV: {csv_path}")

        id_col = detect_column(
            reader.fieldnames,
            ["taluka_id", "id", "code", "taluka_code"],
            "taluka_id",
        )
        lat_col = detect_column(
            reader.fieldnames,
            ["latitude", "lat", "hq_lat", "hq_latitude"],
            "latitude",
        )
        lon_col = detect_column(
            reader.fieldnames,
            ["longitude", "lon", "lng", "long", "hq_lon", "hq_longitude"],
            "longitude",
        )
        name_col = None
        for cand in ["taluka_name", "taluka", "name"]:
            for col in reader.fieldnames:
                if col.strip().lower() == cand:
                    name_col = col
                    break
            if name_col:
                break

        talukas = []
        for row_num, row in enumerate(reader, start=2):
            tid = (row.get(id_col) or "").strip()
            lat_raw = (row.get(lat_col) or "").strip()
            lon_raw = (row.get(lon_col) or "").strip()
            if not tid:
                raise ValueError(f"Missing taluka_id at row {row_num} in {csv_path}")
            try:
                lat = float(lat_raw)
                lon = float(lon_raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid lat/lon ({lat_raw}, {lon_raw}) for {tid} at row {row_num}"
                ) from exc
            if math.isnan(lat) or math.isnan(lon):
                raise ValueError(f"NaN lat/lon for {tid} at row {row_num}")

            talukas.append(
                {
                    "taluka_id": tid,
                    "taluka_name": (row.get(name_col) or "").strip() if name_col else "",
                    "latitude": lat,
                    "longitude": lon,
                }
            )

    if len(talukas) != 76:
        print(
            f"WARNING: Expected 76 taluka rows in {csv_path}, found {len(talukas)}.",
            file=sys.stderr,
        )
    return talukas


def query_osrm_with_retry(
    lon1: float,
    lat1: float,
    lon2: float,
    lat2: float,
    max_retries: int,
    base_backoff: float,
    timeout_sec: float,
) -> dict:
    url = (
        f"{OSRM_BASE_URL}/{lon1},{lat1};{lon2},{lat2}"
        "?overview=simplified&geometries=geojson"
    )
    last_error = "Unknown error"

    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ProjectKairos-v3.1-OSRMMatrixBuilder/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status_code = resp.getcode()
                body = resp.read().decode("utf-8")

            if status_code != 200:
                raise RuntimeError(f"HTTP {status_code}")

            payload = json.loads(body)
            if payload.get("code") != "Ok" or not payload.get("routes"):
                raise RuntimeError(
                    f"OSRM code={payload.get('code')} message={payload.get('message', '')}"
                )

            route = payload["routes"][0]
            return {
                "distance_m": float(route["distance"]),
                "duration_s": float(route["duration"]),
                "geometry": route["geometry"],
            }

        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, ValueError, KeyError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                sleep_s = base_backoff * (2 ** attempt)
                time.sleep(sleep_s)

    raise RuntimeError(f"Failed after {max_retries + 1} attempts ({last_error}) | URL={url}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build OSRM reservoir-to-taluka road matrix and route GeoJSON."
    )
    parser.add_argument(
        "--reservoirs",
        default=str(DEFAULT_RESERVOIRS_PATH),
        help="Path to reservoirs_marathwada.json",
    )
    parser.add_argument(
        "--talukas",
        default=None,
        help="Path to Arnab's taluka_static_metadata.csv (auto-detected if omitted)",
    )
    parser.add_argument(
        "--fuel-rate-inr-per-km",
        type=float,
        default=float(os.environ.get("KAIROS_FUEL_RATE_INR_PER_KM", "42.0")),
        help="Configurable tanker fuel rate in INR per km (or env KAIROS_FUEL_RATE_INR_PER_KM). Default: 42.0",
    )
    parser.add_argument(
        "--rate-limit-sec",
        type=float,
        default=0.2,
        help="Delay in seconds between OSRM requests (default: 0.2s)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Retry count per failed OSRM pair (default: 4)",
    )
    parser.add_argument(
        "--base-backoff-sec",
        type=float,
        default=1.0,
        help="Initial exponential backoff delay in seconds (default: 1.0s)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds (default: 15.0s)",
    )
    parser.add_argument(
        "--out-csv",
        default=str(DEFAULT_OUT_CSV),
        help="Output CSV path (default: data/processed/reservoir_road_matrix_v1_standin.csv)",
    )
    parser.add_argument(
        "--out-geojson",
        default=str(DEFAULT_OUT_GEOJSON),
        help="Output GeoJSON path (default: data/processed/reservoir_routes.geojson)",
    )
    parser.add_argument(
        "--fail-log",
        default=str(DEFAULT_FAIL_LOG),
        help="Failure log path (default: data/processed/osrm_failures.log)",
    )
    args = parser.parse_args()

    reservoirs_path = Path(args.reservoirs)
    if not reservoirs_path.is_file():
        print(f"STOPPING: Reservoirs file not found: {reservoirs_path}", file=sys.stderr)
        sys.exit(1)

    talukas_path = resolve_taluka_csv(args.talukas)

    if "router.project-osrm.org" in OSRM_BASE_URL and args.base_backoff_sec < 1.0:
        print(
            f"WARNING: Clamping base_backoff_sec from {args.base_backoff_sec}s to 1.0s "
            "for public OSRM server politeness.",
            file=sys.stderr,
        )
        args.base_backoff_sec = 1.0

    with reservoirs_path.open("r", encoding="utf-8") as f:
        res_data = json.load(f)
    reservoirs = res_data["reservoirs"]
    talukas = load_talukas(talukas_path)

    total_pairs = len(reservoirs) * len(talukas)
    print(f"Loaded {len(reservoirs)} reservoirs from {reservoirs_path}")
    print(f"Loaded {len(talukas)} talukas from {talukas_path}")
    print(
        f"Querying {total_pairs} pairs | rate_limit={args.rate_limit_sec}s | "
        f"fuel_rate={args.fuel_rate_inr_per_km} INR/km"
    )

    out_csv_path = Path(args.out_csv)
    out_geojson_path = Path(args.out_geojson)
    fail_log_path = Path(args.fail_log)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_geojson_path.parent.mkdir(parents=True, exist_ok=True)
    fail_log_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    features = []
    failures = []
    successful_distances = []

    pair_idx = 0
    for res in reservoirs:
        res_id = res["reservoir_id"]
        res_lat = float(res["latitude"])
        res_lon = float(res["longitude"])

        for tal in talukas:
            pair_idx += 1
            tal_id = tal["taluka_id"]
            tal_lat = float(tal["latitude"])
            tal_lon = float(tal["longitude"])

            if pair_idx > 1 and args.rate_limit_sec > 0:
                time.sleep(args.rate_limit_sec)

            try:
                result = query_osrm_with_retry(
                    lon1=res_lon,
                    lat1=res_lat,
                    lon2=tal_lon,
                    lat2=tal_lat,
                    max_retries=args.max_retries,
                    base_backoff=args.base_backoff_sec,
                    timeout_sec=args.timeout_sec,
                )
                dist_km = round(result["distance_m"] / 1000.0, 3)
                time_min = round(result["duration_s"] / 60.0, 2)
                round_trip_cost = round(2.0 * dist_km * args.fuel_rate_inr_per_km, 2)

                successful_distances.append(dist_km)
                rows.append(
                    {
                        "reservoir_id": res_id,
                        "taluka_id": tal_id,
                        "road_distance_km": dist_km,
                        "drive_time_min": time_min,
                        "round_trip_fuel_cost_inr": round_trip_cost,
                    }
                )
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "reservoir_id": res_id,
                            "reservoir_name": res.get("name", ""),
                            "taluka_id": tal_id,
                            "taluka_name": tal.get("taluka_name", ""),
                            "road_distance_km": dist_km,
                            "drive_time_min": time_min,
                            "round_trip_fuel_cost_inr": round_trip_cost,
                            "fuel_rate_inr_per_km": args.fuel_rate_inr_per_km,
                        },
                        "geometry": result["geometry"],
                    }
                )

            except RuntimeError as err:
                ts = datetime.now(timezone.utc).isoformat()
                log_line = (
                    f"[{ts}] reservoir_id={res_id} ({res_lat},{res_lon}) -> "
                    f"taluka_id={tal_id} ({tal_lat},{tal_lon}) | {err}"
                )
                failures.append(log_line)
                rows.append(
                    {
                        "reservoir_id": res_id,
                        "taluka_id": tal_id,
                        "road_distance_km": "null",
                        "drive_time_min": "null",
                        "round_trip_fuel_cost_inr": "null",
                    }
                )

            if pair_idx % 50 == 0 or pair_idx == total_pairs:
                print(
                    f"Progress: {pair_idx}/{total_pairs} "
                    f"(ok={len(successful_distances)}, failed={len(failures)})"
                )

    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "reservoir_id",
                "taluka_id",
                "road_distance_km",
                "drive_time_min",
                "round_trip_fuel_cost_inr",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    geojson_doc = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "fuel_rate_inr_per_km": args.fuel_rate_inr_per_km,
            "total_pairs": total_pairs,
            "succeeded": len(successful_distances),
            "failed": len(failures),
        },
        "features": features,
    }
    with out_geojson_path.open("w", encoding="utf-8") as f:
        json.dump(geojson_doc, f, indent=2)

    with fail_log_path.open("w", encoding="utf-8") as f:
        if failures:
            f.write("\n".join(failures) + "\n")
        else:
            f.write(
                f"[{datetime.now(timezone.utc).isoformat()}] 0 OSRM failures across {total_pairs} pairs.\n"
            )

    print("\n--- OSRM Road Matrix Build Summary ---")
    print(f"Total pairs : {total_pairs}")
    print(f"Succeeded   : {len(successful_distances)}")
    print(f"Failed      : {len(failures)}")
    if successful_distances:
        min_d = min(successful_distances)
        max_d = max(successful_distances)
        mean_d = sum(successful_distances) / len(successful_distances)
        outliers = [
            (r["reservoir_id"], r["taluka_id"], r["road_distance_km"])
            for r in rows
            if r["road_distance_km"] != "null"
            and (float(r["road_distance_km"]) < 5.0 or float(r["road_distance_km"]) > 250.0)
        ]
        print(
            f"Distance km : min={min_d:.3f} km | max={max_d:.3f} km | mean={mean_d:.3f} km"
        )
        print(
            f"Outside 5-250 km plausibility band: {len(outliers)} pairs"
            + (f" -> {outliers[:10]}" if outliers else "")
        )
    else:
        print("Distance km : N/A (0 successful routes)")
    print(f"Matrix CSV  : {out_csv_path}")
    print(f"Routes JSON : {out_geojson_path}")
    print(f"Failure log : {fail_log_path}")


if __name__ == "__main__":
    main()
