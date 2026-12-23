"""
PROJECT KAIROS - Part 6a: Merge & Validate Sentinel-1 SAR Dekadal Data
Script: 24_merge_sentinel1.py

Merges 10 yearly CSVs (2015-2024) into one combined Sentinel-1 SAR dataset,
then runs QA checks per playbook Section 9.1 (anti-leakage architecture):
- Confirms post_2015_diagnostic flag is True for all rows
- Confirms year range is strictly 2015-2024 (never touches 2002-2013 ML training)

Output: data/processed/sentinel1_sar_combined.csv
"""

import pandas as pd
import glob
import os

RAW_DIR = "../data/raw/sentinel1_sar"
OUT_PATH = "../data/processed/sentinel1_sar_combined.csv"

# ---------------------------------------------------------
# 1. Load and merge all 10 yearly CSVs
# ---------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
print(f"Found {len(csv_files)} CSV files.")

assert len(csv_files) == 10, f"Expected 10 files, found {len(csv_files)}"

dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
print(f"Combined shape: {combined.shape}")
print(f"Columns: {list(combined.columns)}")

# GEE naming quirk (seen in Part 5 too): reducer name "mean" instead of
# the band name "sar_rvi_cropland"
if "mean" in combined.columns and "sar_rvi_cropland" not in combined.columns:
    combined = combined.rename(columns={"mean": "sar_rvi_cropland"})
    print("Renamed column 'mean' -> 'sar_rvi_cropland'")

# ---------------------------------------------------------
# 2. Strict schema and structural validation
# ---------------------------------------------------------
REQUIRED = {
    "taluka_id", "year", "month", "dekad", "sar_rvi_cropland",
    "post_2015_diagnostic"
}
missing_columns = REQUIRED - set(combined.columns)
if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

for col in ["year", "month", "dekad", "sar_rvi_cropland"]:
    combined[col] = pd.to_numeric(combined[col], errors="coerce")

if combined[["year", "month", "dekad"]].isna().any().any():
    raise ValueError("Missing or invalid year/month/dekad values.")

combined["year"] = combined["year"].astype(int)
combined["month"] = combined["month"].astype(int)
combined["dekad"] = combined["dekad"].astype(int)

if not combined["year"].between(2015, 2024).all():
    raise ValueError("SAR dataset contains years outside 2015-2024.")

if not combined["month"].between(1, 12).all():
    raise ValueError("Invalid month values.")

if not combined["dekad"].between(1, 3).all():
    raise ValueError("Invalid dekad values.")

if combined["taluka_id"].isna().any():
    raise ValueError("Missing taluka_id values.")

EXPECTED_ROWS = 76 * 36 * 10
if len(combined) != EXPECTED_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_ROWS} rows, found {len(combined)}."
    )

if combined["taluka_id"].nunique() != 76:
    raise ValueError(
        f"Expected 76 talukas, found {combined['taluka_id'].nunique()}."
    )

year_counts = combined.groupby("year").size()
expected_per_year = 76 * 36
if set(year_counts.index) != set(range(2015, 2025)):
    raise ValueError("One or more years from 2015-2024 are missing.")

if not (year_counts == expected_per_year).all():
    raise ValueError(f"Unexpected yearly row counts:\n{year_counts}")

keys = ["taluka_id", "year", "month", "dekad"]
duplicates = combined.duplicated(keys, keep=False)
if duplicates.any():
    raise ValueError(
        f"Found {int(duplicates.sum())} rows with duplicate taluka/dekad keys."
    )

print(f"Structural validation PASSED: {len(combined)} rows.")
print("All 10 years and 76 talukas are represented exactly.")

# ---------------------------------------------------------
# 3. Anti-leakage validation
# ---------------------------------------------------------
print("\\n--- Anti-Leakage Check ---")
flag_values = combined["post_2015_diagnostic"].astype(str).str.lower()
if not flag_values.isin(["true", "1"]).all():
    raise ValueError("Some rows are not tagged post_2015_diagnostic=True.")

print("PASSED: Every row is tagged post_2015_diagnostic=True.")

# ---------------------------------------------------------
# 4. Missingness report
# ---------------------------------------------------------
print("\\nNaN check per column:")
nan_counts = combined.isna().sum()
print(nan_counts[nan_counts > 0] if nan_counts.sum() > 0 else "No NaNs found.")

nan_pct = combined["sar_rvi_cropland"].isna().mean() * 100
print(f"\\nsar_rvi_cropland missing: {nan_pct:.2f}%")

# Scene-count provenance is optional for legacy exports, but report it.
if "scene_count" in combined.columns:
    combined["scene_count"] = pd.to_numeric(
        combined["scene_count"], errors="coerce"
    )
    if (combined["scene_count"].dropna() < 0).any():
        raise ValueError("Negative scene_count found.")
    print("Scene-count provenance column found.")
else:
    print("WARNING: scene_count provenance is absent from these input CSVs.")

# ---------------------------------------------------------
# 5. RVI mathematical bounds
# ---------------------------------------------------------
# Formula: 4*VH/(VV+VH). For nonnegative VV and VH, its
# mathematical range is 0 to 4, not 0 to 1.
print("\\nsar_rvi_cropland stats:")
print(combined["sar_rvi_cropland"].describe())

valid_rvi = combined["sar_rvi_cropland"].dropna()
bad_rvi = valid_rvi[(valid_rvi < 0) | (valid_rvi > 4)]

combined["sar_rvi_outlier_flag"] = (
    (combined["sar_rvi_cropland"] < 0) |
    (combined["sar_rvi_cropland"] > 4)
).fillna(False)

if len(bad_rvi):
    raise ValueError(
        f"Found {len(bad_rvi)} RVI values outside the mathematical [0,4] bounds. "
        "Inspect source values; they will not be silently clipped."
    )

print("RVI bounds PASSED: all non-missing values are within [0,4].")

# ---------------------------------------------------------
# 6. Missingness comparison by season
# ---------------------------------------------------------
monsoon = combined[combined["month"].isin([7, 8])]
other = combined[~combined["month"].isin([7, 8])]

monsoon_nan_pct = monsoon["sar_rvi_cropland"].isna().mean() * 100
other_nan_pct = other["sar_rvi_cropland"].isna().mean() * 100

print(f"\\nMissing RVI, Jul-Aug: {monsoon_nan_pct:.2f}%")
print(f"Missing RVI, rest of year: {other_nan_pct:.2f}%")
print("Seasonal missingness comparison reported; this alone does not prove cloud immunity.")

# ---------------------------------------------------------
# 8. Compute sar_rvi_z (standardized against 2015-2024 dekadal moments,
#    per playbook Section 7.1)
# ---------------------------------------------------------
dekad_stats = combined.groupby("dekad")["sar_rvi_cropland"].agg(["mean", "std"]).reset_index()
dekad_stats.columns = ["dekad", "dekad_mean", "dekad_std"]
combined = combined.merge(dekad_stats, on="dekad", how="left")
combined["sar_rvi_z"] = (combined["sar_rvi_cropland"] - combined["dekad_mean"]) / combined["dekad_std"]
combined = combined.drop(columns=["dekad_mean", "dekad_std"])

print(f"\nsar_rvi_z stats (standardized anomaly):")
print(combined["sar_rvi_z"].describe())

# ---------------------------------------------------------
# 9. Save combined output
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
combined.to_csv(OUT_PATH, index=False)
print(f"\nSaved combined dataset: {OUT_PATH}")
print(f"Final shape: {combined.shape}")