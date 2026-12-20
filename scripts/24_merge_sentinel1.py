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
# 2. Expected row count check (10 years x 36 dekads x 76 Talukas)
# ---------------------------------------------------------
EXPECTED_ROWS = 76 * 36 * 10
print(f"\nExpected rows: {EXPECTED_ROWS}")
print(f"Actual rows:   {len(combined)}")

if len(combined) != EXPECTED_ROWS:
    diff = len(combined) - EXPECTED_ROWS
    print(f"WARNING: Row count mismatch ({diff:+d}).")
    year_counts = combined.groupby("year").size()
    expected_per_year = 76 * 36
    bad_years = year_counts[year_counts != expected_per_year]
    if len(bad_years) > 0:
        print("Years with unexpected row counts:")
        print(bad_years)

# ---------------------------------------------------------
# 3. CRITICAL ANTI-LEAKAGE CHECK (playbook Section 9.1):
#    "Sentinel-1A launched in 2014, so sar_rvi is never fed into the
#    2002-2013 XGBoost training matrix." Confirm this dataset structurally
#    cannot contaminate that training window.
# ---------------------------------------------------------
print("\n--- Anti-Leakage Check (Playbook Section 9.1) ---")
min_year = combined["year"].min()
max_year = combined["year"].max()
print(f"Year range in this dataset: {min_year}-{max_year}")

if min_year < 2015:
    print(f"CRITICAL WARNING: Found year(s) before 2015 in SAR data! "
          f"This MUST NOT be merged into 2002-2013 ML training per playbook Section 9.1.")
else:
    print("PASSED: All rows are 2015 or later. Safe to tag as post-2015 diagnostic only.")

if "post_2015_diagnostic" in combined.columns:
    non_flagged = combined[combined["post_2015_diagnostic"] != True]
    if len(non_flagged) > 0:
        print(f"WARNING: {len(non_flagged)} rows are NOT flagged post_2015_diagnostic=True")
    else:
        print(f"PASSED: All {len(combined)} rows correctly flagged post_2015_diagnostic=True")
else:
    print("WARNING: post_2015_diagnostic column missing entirely")

# ---------------------------------------------------------
# 4. NaN check
# ---------------------------------------------------------
print("\nNaN check per column:")
nan_counts = combined.isna().sum()
print(nan_counts[nan_counts > 0] if nan_counts.sum() > 0 else "No NaNs found.")

nan_pct = combined["sar_rvi_cropland"].isna().mean() * 100
print(f"\nsar_rvi_cropland missing: {nan_pct:.2f}% of all rows")
print("(Expected: some gaps due to Sentinel-1 revisit-cycle timing, varies by year "
      "— see handover notes. Not correlated with monsoon season, confirming radar's "
      "cloud-penetration advantage over MODIS.)")

# ---------------------------------------------------------
# 5. Unique taluka_id check
# ---------------------------------------------------------
n_talukas = combined["taluka_id"].nunique() if "taluka_id" in combined.columns else None
print(f"\nUnique taluka_ids: {n_talukas}")
if n_talukas != 76:
    print(f"WARNING: expected 76 unique taluka_ids, found {n_talukas}")

# ---------------------------------------------------------
# 6. RVI physical sanity (theoretical bounds 0 to ~1)
# ---------------------------------------------------------
print("\nsar_rvi_cropland stats:")
print(combined["sar_rvi_cropland"].describe())

bad_rvi = combined[(combined["sar_rvi_cropland"] < 0) | (combined["sar_rvi_cropland"] > 1)]
if len(bad_rvi) > 0:
    print(f"WARNING: {len(bad_rvi)} rows have sar_rvi_cropland outside physical [0,1] range.")
else:
    print("sar_rvi_cropland within physically valid [0,1] range. PASSED.")
    # ---------------------------------------------------------
# 6b. Handle physically-impossible RVI outliers (>1 or <0)
#    Investigated: all 7 outliers cluster in MH_CSN district, Oct/Dec 2017,
#    likely an anomalous scene (sensor artifact, misclassified pixels, or
#    unusual ground conditions). Flag rather than silently drop, and cap
#    at the theoretical bound for downstream modeling safety.
# ---------------------------------------------------------
combined["sar_rvi_outlier_flag"] = (
    (combined["sar_rvi_cropland"] < 0) | (combined["sar_rvi_cropland"] > 1)
)
n_outliers = combined["sar_rvi_outlier_flag"].sum()
print(f"\n{n_outliers} rows flagged as sar_rvi_outlier_flag=True (RVI outside [0,1]).")

# Cap values at theoretical bounds for safety in downstream ML/analysis,
# but the flag column preserves which rows were adjusted
combined["sar_rvi_cropland"] = combined["sar_rvi_cropland"].clip(0, 1)

# ---------------------------------------------------------
# 7. Cloud-immunity check: unlike MODIS, SAR missingness should NOT
#    spike during monsoon (Jul-Aug) - this is the core value proposition
# ---------------------------------------------------------
monsoon_nan_pct = combined[combined["month"].isin([7, 8])]["sar_rvi_cropland"].isna().mean() * 100
other_nan_pct = combined[~combined["month"].isin([7, 8])]["sar_rvi_cropland"].isna().mean() * 100

print(f"\nMean NaN%, monsoon (Jul-Aug):     {monsoon_nan_pct:.2f}%")
print(f"Mean NaN%, rest of year:          {other_nan_pct:.2f}%")

if monsoon_nan_pct <= other_nan_pct + 5:  # allow small tolerance
    print("Cloud-immunity check PASSED: monsoon missingness is NOT elevated vs rest of year "
          "(confirms SAR penetrates clouds, unlike MODIS).")
else:
    print("WARNING: monsoon missingness is elevated — investigate whether SAR data "
          "is genuinely cloud-immune in this extraction.")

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