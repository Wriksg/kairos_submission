"""
PROJECT KAIROS - Part 8: Master Parquet Assembly
Script: 26_build_master_parquet.py

Merges all dekadal datasets into one unified panel:
- Base: CHIRPS + ERA5-Land (1981-2024, 44 years) - defines the full year range
- Left-joined: MODIS NDVI (2002-2024, NaN before 2002)
- Left-joined: Sentinel-1 SAR (2015-2024, NaN before 2015, flagged diagnostic)
- Left-joined: NOAA ONI/DMI (1981-2024)
- Left-joined (static, no year dim): taluka_static_metadata (cropland, population)

Enforces strict dtypes per playbook Section 9.1:
- float32 for continuous variables
- int16 for counts
- string for IDs

Output: data/processed/kairos_raw_dekadal.parquet
"""

import pandas as pd
import numpy as np
import os

PROCESSED_DIR = "../data/processed"

# ---------------------------------------------------------
# 1. Load base: CHIRPS (1981-2024)
# ---------------------------------------------------------
print("Loading CHIRPS (base)...")
chirps = pd.read_csv(os.path.join(PROCESSED_DIR, "chirps_dekadal_combined.csv"))
print(f"  CHIRPS shape: {chirps.shape}")

# Keep only the columns we need from CHIRPS, drop GEE artifacts
chirps_keep = chirps[[
    "taluka_id", "taluka_name", "district_name", "year", "month", "dekad",
    "rain_mm", "dry_days", "max_dry_spell_days"
]].copy()

# ---------------------------------------------------------
# 2. Load ERA5-Land (1981-2024), merge onto base
# ---------------------------------------------------------
print("Loading ERA5-Land...")
era5 = pd.read_csv(os.path.join(PROCESSED_DIR, "era5_dekadal_combined.csv"))
print(f"  ERA5 shape: {era5.shape}")

era5_keep = era5[[
    "taluka_id", "year", "month", "dekad",
    "tmean_c", "tmax_c", "td_c", "pet_mm", "sm_rz_m3m3"
]].copy()

master = chirps_keep.merge(
    era5_keep, on=["taluka_id", "year", "month", "dekad"], how="left"
)
print(f"  After ERA5 merge: {master.shape}")

# ---------------------------------------------------------
# 3. Load MODIS NDVI (2002-2024), left-join (NaN before 2002)
# ---------------------------------------------------------
print("Loading MODIS NDVI...")
modis = pd.read_csv(os.path.join(PROCESSED_DIR, "modis_ndvi_combined.csv"))
print(f"  MODIS shape: {modis.shape}")

modis_keep = modis[[
    "taluka_id", "year", "month", "dekad",
    "ndvi_cropland", "modis_missing_pct", "sar_failover_active"
]].copy()

master = master.merge(
    modis_keep, on=["taluka_id", "year", "month", "dekad"], how="left"
)
print(f"  After MODIS merge: {master.shape}")

# ---------------------------------------------------------
# 4. Load Sentinel-1 SAR (2015-2024), left-join (NaN before 2015)
#    CRITICAL: per playbook Section 9.1, this must stay flagged as
#    post-2015 diagnostic and never silently used pre-2015.
# ---------------------------------------------------------
print("Loading Sentinel-1 SAR...")
sar = pd.read_csv(os.path.join(PROCESSED_DIR, "sentinel1_sar_combined.csv"))
print(f"  SAR shape: {sar.shape}")

sar_keep = sar[[
    "taluka_id", "year", "month", "dekad",
    "sar_rvi_cropland", "sar_rvi_z", "post_2015_diagnostic", "sar_rvi_outlier_flag"
]].copy()

master = master.merge(
    sar_keep, on=["taluka_id", "year", "month", "dekad"], how="left"
)
print(f"  After SAR merge: {master.shape}")

# Verify: confirm no SAR data leaked into pre-2015 rows
pre2015_sar_leak = master[(master["year"] < 2015) & (master["sar_rvi_cropland"].notna())]
if len(pre2015_sar_leak) > 0:
    print(f"  CRITICAL WARNING: {len(pre2015_sar_leak)} pre-2015 rows have non-null SAR data!")
else:
    print("  PASSED: Zero SAR data leakage into pre-2015 rows.")

# Fill post_2015_diagnostic as False (not NaN) for pre-2015 rows, for clarity
master["post_2015_diagnostic"] = master["post_2015_diagnostic"].fillna(False)

# ---------------------------------------------------------
# 5. Load NOAA ONI/DMI (1981-2024), left-join
# ---------------------------------------------------------
print("Loading NOAA teleconnections...")
noaa = pd.read_csv(os.path.join(PROCESSED_DIR, "noaa_teleconnections_dekadal.csv"))
print(f"  NOAA shape: {noaa.shape}")

master = master.merge(
    noaa, on=["year", "month", "dekad"], how="left"
)
print(f"  After NOAA merge: {master.shape}")

# ---------------------------------------------------------
# 6. Load static metadata (cropland, population), left-join on taluka_id only
# ---------------------------------------------------------
print("Loading static metadata...")
static = pd.read_csv(os.path.join(PROCESSED_DIR, "taluka_static_metadata.csv"))
print(f"  Static shape: {static.shape}")

static_keep = static[[
    "taluka_id", "area_km2", "cropland_km2", "cropland_pct",
    "population_total", "centroid_lat", "centroid_lon"
]].copy()

master = master.merge(static_keep, on="taluka_id", how="left")
print(f"  After static merge: {master.shape}")

# ---------------------------------------------------------
# 7. Derived field: dekad_of_year (1-36), per playbook Section 7.3 keys
# ---------------------------------------------------------
master["dekad_of_year"] = (master["month"] - 1) * 3 + master["dekad"]

# ---------------------------------------------------------
# 8. QA CHECKS before saving
# ---------------------------------------------------------
print("\n--- QA Checks ---")

EXPECTED_ROWS = 76 * 36 * 44  # 1981-2024
print(f"Expected rows (76 Talukas x 36 dekads x 44 years): {EXPECTED_ROWS}")
print(f"Actual rows: {len(master)}")
if len(master) != EXPECTED_ROWS:
    print(f"WARNING: row count mismatch ({len(master) - EXPECTED_ROWS:+d})")

n_talukas = master["taluka_id"].nunique()
print(f"\nUnique taluka_ids: {n_talukas}")
if n_talukas != 76:
    print(f"WARNING: expected 76, found {n_talukas}")

# Zero NaNs expected in CHIRPS/ERA5 (1981-2024 full coverage per playbook)
print("\nNaN check - CHIRPS/ERA5 columns (should be 0 NaNs, full 1981-2024 coverage):")
core_cols = ["rain_mm", "dry_days", "tmean_c", "tmax_c", "td_c", "pet_mm", "sm_rz_m3m3"]
for col in core_cols:
    n_nan = master[col].isna().sum()
    status = "OK" if n_nan == 0 else f"WARNING: {n_nan} NaNs"
    print(f"  {col}: {status}")

# MODIS should have NaN before 2002 (that's expected/correct)
n_modis_nan = master[master["year"] >= 2002]["ndvi_cropland"].isna().sum()
n_modis_pre2002 = master[master["year"] < 2002]["ndvi_cropland"].isna().sum()
n_modis_pre2002_total = len(master[master["year"] < 2002])
print(f"\nMODIS ndvi_cropland:")
print(f"  NaN in pre-2002 rows: {n_modis_pre2002} / {n_modis_pre2002_total} (expect: all NaN, no MODIS data exists)")
print(f"  NaN in 2002+ rows (should be low, real cloud gaps only): {n_modis_nan}")

# SAR should have NaN before 2015
n_sar_pre2015_total = len(master[master["year"] < 2015])
n_sar_pre2015_nan = master[master["year"] < 2015]["sar_rvi_cropland"].isna().sum()
print(f"\nSAR sar_rvi_cropland:")
print(f"  NaN in pre-2015 rows: {n_sar_pre2015_nan} / {n_sar_pre2015_total} (expect: ALL NaN - anti-leakage)")
if n_sar_pre2015_nan != n_sar_pre2015_total:
    print(f"  CRITICAL: SAR data leaked into pre-2015! Investigate immediately.")
else:
    print(f"  PASSED: confirmed zero SAR leakage into pre-2015 training window.")

# ---------------------------------------------------------
# 9. Enforce strict dtypes per playbook Section 9.1
# ---------------------------------------------------------
print("\n--- Enforcing dtypes ---")

string_cols = ["taluka_id", "taluka_name", "district_name"]
int16_cols = ["year", "month", "dekad", "dekad_of_year", "dry_days"]
float32_cols = [
    "rain_mm", "max_dry_spell_days", "tmean_c", "tmax_c", "td_c", "pet_mm",
    "sm_rz_m3m3", "ndvi_cropland", "modis_missing_pct", "sar_rvi_cropland",
    "sar_rvi_z", "oni_nino34", "iod_dmi", "area_km2", "cropland_km2",
    "cropland_pct", "centroid_lat", "centroid_lon"
]
bool_cols = ["sar_failover_active", "post_2015_diagnostic", "sar_rvi_outlier_flag"]
int32_cols = ["population_total"]

for col in string_cols:
    master[col] = master[col].astype("string")

for col in int16_cols:
    master[col] = master[col].astype("int16")

for col in float32_cols:
    if col in master.columns:
        master[col] = master[col].astype("float32")

for col in bool_cols:
    if col in master.columns:
        master[col] = master[col].fillna(False).astype("bool")

for col in int32_cols:
    if col in master.columns:
        master[col] = master[col].astype("int32")

print("Dtypes enforced. Final schema:")
print(master.dtypes)

# ---------------------------------------------------------
# 10. Save as Parquet
# ---------------------------------------------------------
OUT_PATH = os.path.join(PROCESSED_DIR, "kairos_raw_dekadal.parquet")
master.to_parquet(OUT_PATH, engine="pyarrow", index=False)

file_size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
print(f"\nSaved: {OUT_PATH}")
print(f"File size: {file_size_mb:.2f} MB (target: <25 MB per playbook Section 9.1)")
print(f"Final shape: {master.shape}")

if file_size_mb > 25:
    print("WARNING: file exceeds 25MB target. Consider further dtype optimization.")
else:
    print("PASSED: file size within target.")