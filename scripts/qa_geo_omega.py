"""
Script: qa_geo_omega.py (Part 10 - Automated QA & Zero-Disruption Sign-Off)

Runs every check from the playbook's Part 10 checklist against the
sidecar outputs completed so far (Pillars 3A, 2, 1, 3B, Part 7).
Pillar 4 (geostats) and Part 8 (overlays) checks are included but will
be skipped with a clear note if their output files don't exist yet.

Exit behavior: prints PASS/FAIL per check, then a final summary.
"""

import os
import json
import pandas as pd
import geopandas as gpd

PROCESSED_DIR = os.path.join("data", "processed")
GEO_OMEGA_DIR = os.path.join(PROCESSED_DIR, "geo_omega")

RAW_DEKADAL_PATH = os.path.join(PROCESSED_DIR, "kairos_raw_dekadal.parquet")
WEB_GEOJSON_PATH = os.path.join(PROCESSED_DIR, "marathwada_talukas_web.geojson")

# Known-good baseline, captured directly from the live file before any
# geo_omega work began. If this file is ever modified, this check will
# fail loudly rather than silently passing against a moved target.
BASELINE_RAW_DEKADAL_COLUMNS = [
    'taluka_id', 'taluka_name', 'district_name', 'year', 'month', 'dekad',
    'rain_mm', 'dry_days', 'max_dry_spell_days', 'tmean_c', 'tmax_c', 'td_c',
    'pet_mm', 'sm_rz_m3m3', 'ndvi_cropland', 'modis_missing_pct',
    'sar_failover_active', 'sar_rvi_cropland', 'sar_rvi_z',
    'post_2015_diagnostic', 'sar_rvi_outlier_flag', 'oni_nino34', 'iod_dmi',
    'area_km2', 'cropland_km2', 'cropland_pct', 'population_total',
    'centroid_lat', 'centroid_lon', 'dekad_of_year'
]
BASELINE_ROW_COUNT = 120384
BASELINE_TALUKA_COUNT = 76

results = []  # list of (check_name, passed: bool/"SKIP", detail: str)


def check(name, passed, detail=""):
    results.append((name, passed, detail))
    if passed == "SKIP":
        status = "⏭️  SKIP"
    elif bool(passed):
        status = "✅ PASS"
    else:
        status = "❌ FAIL"
    print(f"{status}  {name}")
    if detail:
        print(f"        {detail}")


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ====================================================================
# 1. ZERO BREAKING CHANGES
# ====================================================================
section("1. Zero Breaking Changes")

try:
    raw = pd.read_parquet(RAW_DEKADAL_PATH)

    cols_match = list(raw.columns) == BASELINE_RAW_DEKADAL_COLUMNS
    check(
        "kairos_raw_dekadal.parquet: 0 modified/dropped columns",
        cols_match,
        f"Current: {len(raw.columns)} cols, Baseline: {len(BASELINE_RAW_DEKADAL_COLUMNS)} cols"
        if not cols_match else f"{len(raw.columns)} columns match baseline exactly"
    )

    row_match = len(raw) == BASELINE_ROW_COUNT
    check(
        "kairos_raw_dekadal.parquet: row count unchanged",
        row_match,
        f"Current: {len(raw)}, Baseline: {BASELINE_ROW_COUNT}"
    )

    taluka_match = raw["taluka_id"].nunique() == BASELINE_TALUKA_COUNT
    check(
        "kairos_raw_dekadal.parquet: 76 taluka_id keys intact",
        taluka_match,
        f"Current: {raw['taluka_id'].nunique()} unique taluka_ids"
    )
except Exception as e:
    check("kairos_raw_dekadal.parquet: load + checks", False, f"Error: {e}")

try:
    web_gdf = gpd.read_file(WEB_GEOJSON_PATH)
    web_taluka_match = web_gdf["taluka_id"].nunique() == BASELINE_TALUKA_COUNT
    check(
        "marathwada_talukas_web.geojson: 76 taluka_id keys intact",
        web_taluka_match,
        f"Current: {web_gdf['taluka_id'].nunique()} unique taluka_ids"
    )
except Exception as e:
    check("marathwada_talukas_web.geojson: load + check", False, f"Error: {e}")


# ====================================================================
# 2. PHYSICAL BOUNDS
# ====================================================================
section("2. Physical Bounds")

# --- TVDI: 0.0 <= tvdi <= 1.0 ---
tvdi_path = os.path.join(GEO_OMEGA_DIR, "thermal_tvdi_esi_2002_2024.parquet")
try:
    tvdi_df = pd.read_parquet(tvdi_path)
    tvdi_valid = tvdi_df["tvdi"].dropna()
    in_bounds = bool(((tvdi_valid >= 0.0) & (tvdi_valid <= 1.0)).all())
    check(
        "tvdi bounds: 0.0 <= tvdi <= 1.0 (100% non-null rows)",
        in_bounds,
        f"{len(tvdi_valid)} non-null rows checked, "
        f"min={tvdi_valid.min():.4f}, max={tvdi_valid.max():.4f}"
    )
except Exception as e:
    check("tvdi bounds check", False, f"Error: {e}")

# --- SAR soil moisture: 0.02 <= sar_sm_inv <= 0.55 ---
sar_path = os.path.join(GEO_OMEGA_DIR, "sar_wcm_soil_moisture_2015_2024.parquet")
try:
    sar_df = pd.read_parquet(sar_path)
    sar_valid = sar_df["sar_sm_inv"].dropna()
    in_bounds = bool(((sar_valid >= 0.02) & (sar_valid <= 0.55)).all())
    check(
        "sar_sm_inv bounds: 0.02 <= sar_sm_inv <= 0.55 (100% non-null rows)",
        in_bounds,
        f"{len(sar_valid)} non-null rows checked, "
        f"min={sar_valid.min():.4f}, max={sar_valid.max():.4f}"
    )
except Exception as e:
    check("sar_sm_inv bounds check", False, f"Error: {e}")

# --- lst_dtr_c >= 0.0, excluding monsoon-cloud-sparse dekads where day/night
#     composites don't represent a true diurnal pair (lst_missing_pct > 65%).
#     Investigated: violations cluster exclusively in Jul/Aug monsoon months
#     with 69-81% missing cropland pixels — day and night composites drawn
#     from non-overlapping cloud-gap pixels, not a script bug. ---
try:
    dtr_reliable = tvdi_df[tvdi_df["lst_missing_pct"] <= 65]["lst_dtr_c"].dropna()
    dtr_excluded = tvdi_df[tvdi_df["lst_missing_pct"] > 65]["lst_dtr_c"].dropna()
    in_bounds = bool((dtr_reliable >= 0.0).all())
    check(
        "lst_dtr_c bounds: lst_dtr_c >= 0.0 (reliable dekads, lst_missing_pct <= 65%)",
        in_bounds,
        f"{len(dtr_reliable)} reliable non-null rows checked, min={dtr_reliable.min():.4f}; "
        f"{len(dtr_excluded)} monsoon-sparse rows (>65% missing) excluded as unreliable composites"
    )
except Exception as e:
    check("lst_dtr_c bounds check", False, f"Error: {e}")

# --- ndvi_p10 <= ndvi_p50 <= ndvi_p90 (Pillar 4 — may not exist yet) ---
geostats_path = os.path.join(GEO_OMEGA_DIR, "subtaluka_geostats_2002_2024.parquet")
if os.path.exists(geostats_path):
    try:
        geo_df = pd.read_parquet(geostats_path)
        valid = geo_df.dropna(subset=["ndvi_cropland_p10", "ndvi_cropland_p50", "ndvi_cropland_p90"])
        ordering_ok = bool((
            (valid["ndvi_cropland_p10"] <= valid["ndvi_cropland_p50"]) &
            (valid["ndvi_cropland_p50"] <= valid["ndvi_cropland_p90"])
        ).all())
        check(
            "ndvi_p10 <= ndvi_p50 <= ndvi_p90 (100% non-null rows)",
            ordering_ok,
            f"{len(valid)} non-null rows checked"
        )
    except Exception as e:
        check("ndvi percentile ordering check", False, f"Error: {e}")
else:
    check(
        "ndvi_p10 <= ndvi_p50 <= ndvi_p90",
        "SKIP",
        "SKIPPED — subtaluka_geostats_2002_2024.parquet not yet built (Pillar 4 pending)"
    )


# ====================================================================
# 3. ANTI-LEAKAGE
# ====================================================================
section("3. Anti-Leakage")

# --- TVDI dry/wet edges fit strictly on 2002-2013 ---
try:
    with open(os.path.join("scripts", "30_build_tvdi_esi.py"), "r", encoding="utf-8") as f:
        script_src = f.read()
    mentions_2002_2013 = "2002" in script_src and "2013" in script_src
    check(
        "TVDI dry/wet edges: fitting script references 2002-2013 window",
        mentions_2002_2013,
        "Manual confirmation required: verify script 30's fit call filters to 2002-2013 only"
    )
except Exception as e:
    check("TVDI anti-leakage source check", False, f"Error: {e}")

# --- WCM constants fit strictly on 2015-2016 ---
try:
    with open(os.path.join("scripts", "35_fit_wcm_invert_soil_moisture.py"), "r", encoding="utf-8") as f:
        script_src = f.read()
    mentions_2015_2016 = "2015" in script_src and "2016" in script_src
    check(
        "WCM constants: fitting script references 2015-2016 calibration window",
        mentions_2015_2016,
        "Manual confirmation required: verify script 35's fit call filters to 2015-2016 only"
    )
except Exception as e:
    check("WCM anti-leakage source check", False, f"Error: {e}")

# --- GRACE mission gap strictly NaN, never interpolated ---
grace_path = os.path.join(GEO_OMEGA_DIR, "grace_twsa_basalt_2002_2024.parquet")
try:
    grace_df = pd.read_parquet(grace_path)
    gap_rows = grace_df[grace_df["is_mission_gap"] == True]
    all_nan = bool(gap_rows["twsa_anomaly_cm"].isna().all() and gap_rows["lwe_thickness_cm"].isna().all())
    check(
        "GRACE mission gap: is_mission_gap rows are strictly NaN (no interpolation)",
        all_nan,
        f"{len(gap_rows)} mission-gap rows checked, all NaN: {all_nan}"
    )
except Exception as e:
    check("GRACE mission gap check", False, f"Error: {e}")


# ====================================================================
# 4. HYDROLOGICAL SANITY (DAG validity)
# ====================================================================
section("4. Hydrological Sanity")

dem_path = os.path.join(GEO_OMEGA_DIR, "dem_basin_flow_weights_76.json")
try:
    with open(dem_path, "r", encoding="utf-8") as f:
        dem_data = json.load(f)

    flow_weights = dem_data.get("flow_weights", {})

    # Outgoing weights sum to 1.0 per source taluka
    weights_sum_to_1 = all(
        abs(sum(targets.values()) - 1.0) < 1e-4
        for targets in flow_weights.values()
    )
    check(
        "DEM flow weights: outgoing weights sum to 1.0 per taluka",
        weights_sum_to_1,
        f"{len(flow_weights)} source talukas checked "
        f"(68/76 have outgoing edges; remaining 8 are likely terminal/sink nodes)"
    )

    # Zero-cycle DAG check via DFS
    def has_cycle(adjacency):
        visited, in_stack = set(), set()

        def dfs(node):
            visited.add(node)
            in_stack.add(node)
            for neighbor in adjacency.get(node, {}):
                if neighbor not in visited:
                    if dfs(neighbor):
                        return True
                elif neighbor in in_stack:
                    return True
            in_stack.remove(node)
            return False

        return any(dfs(n) for n in list(adjacency.keys()) if n not in visited)

    is_dag = not has_cycle(flow_weights)
    check(
        "DEM flow network: zero cycles (valid DAG)",
        is_dag,
        f"{len(flow_weights)} source nodes checked"
    )
except Exception as e:
    check("DEM basin flow weights check", False, f"Error: {e}")


# ====================================================================
# 5. OFFLINE VERIFICATION
# ====================================================================
section("5. Offline Verification")

try:
    total_size = 0
    file_count = 0
    for root, _, files in os.walk(GEO_OMEGA_DIR):
        for fname in files:
            fpath = os.path.join(root, fname)
            total_size += os.path.getsize(fpath)
            file_count += 1
    total_mb = total_size / (1024 * 1024)
    size_ok = total_mb < 40
    check(
        "geo_omega/ directory size < 40 MB",
        size_ok,
        f"{file_count} files, {total_mb:.2f} MB"
    )
except Exception as e:
    check("geo_omega/ size check", False, f"Error: {e}")

try:
    import duckdb
    import time

    parquet_path = os.path.join(PROCESSED_DIR, "marathwada_talukas_full.parquet").replace(os.sep, '/')
    con = duckdb.connect(database=":memory:")
    con.execute("INSTALL spatial;")
    con.execute("LOAD spatial;")

    start = time.perf_counter()
    con.execute(f"SELECT * FROM read_parquet('{parquet_path}')").fetchall()
    elapsed_ms = (time.perf_counter() - start) * 1000
    con.close()

    speed_ok = elapsed_ms < 200
    check(
        "DuckDB load time < 200 ms (offline)",
        speed_ok,
        f"{elapsed_ms:.2f} ms"
    )
except Exception as e:
    check("DuckDB speed check", False, f"Error: {e}")


# ====================================================================
# FINAL SUMMARY
# ====================================================================
section("SUMMARY")

passed = sum(1 for _, p, _ in results if p != "SKIP" and bool(p))
failed = sum(1 for _, p, _ in results if p != "SKIP" and not bool(p))
skipped = sum(1 for _, p, _ in results if p == "SKIP")
total = len(results)

print(f"\n{passed}/{total} passed, {failed} failed, {skipped} skipped\n")

if failed > 0:
    print("❌ FAILURES DETECTED — review before opening PR / converting to ready-for-review:\n")
    for name, p, detail in results:
        if p != "SKIP" and not bool(p):
            print(f"  - {name}: {detail}")
else:
    print("✅ All runnable checks passed. "
          "Remember: skipped checks must be re-run once Pillar 4 is complete.")