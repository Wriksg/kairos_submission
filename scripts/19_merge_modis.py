"""
PROJECT KAIROS - Part 5: Merge & Validate MODIS NDVI Dekadal Data
Script: 19_merge_modis.py

Merges 23 yearly CSVs (2002-2024) into one combined MODIS NDVI dataset,
then runs QA checks per the master architecture doc's Part 10.1 standard:
- modis_missing_pct spikes realistically (30-70%) during Jul-Aug monsoon dekads
- drops below 10% during winter/summer dekads

Output: data/processed/modis_ndvi_combined.csv
"""

import pandas as pd
import glob
import os

RAW_DIR = "../data/raw/modis_ndvi_v2"
OUT_PATH = "../data/processed/modis_ndvi_combined.csv"

# ---------------------------------------------------------
# 1. Load and merge all 23 yearly CSVs
# ---------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
print(f"Found {len(csv_files)} CSV files.")

assert len(csv_files) == 23, f"Expected 23 files, found {len(csv_files)}"

dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
print(f"Combined shape: {combined.shape}")
print(f"Columns: {list(combined.columns)}")

# GEE sometimes outputs the reducer name ("mean") instead of the band name
# ("ndvi_cropland") depending on how the image passed through masking/conditionals.
# Rename it here to match the expected schema.
if "mean" in combined.columns and "ndvi_cropland" not in combined.columns:
    combined = combined.rename(columns={"mean": "ndvi_cropland"})
    print("Renamed column 'mean' -> 'ndvi_cropland'")

# ---------------------------------------------------------
# 2. Expected row count check (23 years x 36 dekads x 76 Talukas)
# ---------------------------------------------------------
EXPECTED_ROWS = 76 * 36 * 23
print(f"\nExpected rows: {EXPECTED_ROWS}")
print(f"Actual rows:   {len(combined)}")

if len(combined) != EXPECTED_ROWS:
    diff = len(combined) - EXPECTED_ROWS
    print(f"WARNING: Row count mismatch ({diff:+d}). Investigating by year...")
    year_counts = combined.groupby("year").size()
    expected_per_year = 76 * 36
    bad_years = year_counts[year_counts != expected_per_year]
    if len(bad_years) > 0:
        print("Years with unexpected row counts:")
        print(bad_years)

# ---------------------------------------------------------
# 3. NaN check
# ---------------------------------------------------------
print("\nNaN check per column:")
nan_counts = combined.isna().sum()
print(nan_counts[nan_counts > 0] if nan_counts.sum() > 0 else "No NaNs found.")

# Rows with NaN ndvi_cropland likely represent dekads with zero valid
# cropland pixels (100% cloud-obscured) - this is expected, not corrupted data,
# but should correlate with modis_missing_pct = 100
nan_ndvi_rows = combined[combined["ndvi_cropland"].isna()]
if len(nan_ndvi_rows) > 0:
    pct_100_missing = (nan_ndvi_rows["modis_missing_pct"] >= 99.9).sum()
    print(f"\n{len(nan_ndvi_rows)} rows have NaN ndvi_cropland.")
    print(f"Of those, {pct_100_missing} have modis_missing_pct >= 99.9% (expected/consistent).")
    if pct_100_missing < len(nan_ndvi_rows):
        print(f"WARNING: {len(nan_ndvi_rows) - pct_100_missing} NaN rows do NOT have ~100% missingness — investigate.")

# ---------------------------------------------------------
# 4. Unique taluka_id check
# ---------------------------------------------------------
n_talukas = combined["taluka_id"].nunique() if "taluka_id" in combined.columns else None
print(f"\nUnique taluka_ids: {n_talukas}")
if n_talukas != 76:
    print(f"WARNING: expected 76 unique taluka_ids, found {n_talukas}")

# ---------------------------------------------------------
# 5. ndvi_cropland sanity (should be roughly -0.2 to 1.0, typically 0.1-0.9 for cropland)
# ---------------------------------------------------------
print("\nndvi_cropland stats:")
print(combined["ndvi_cropland"].describe())

bad_ndvi = combined[(combined["ndvi_cropland"] < -1) | (combined["ndvi_cropland"] > 1)]
if len(bad_ndvi) > 0:
    print(f"WARNING: {len(bad_ndvi)} rows have ndvi_cropland outside physical [-1,1] range.")
else:
    print("ndvi_cropland within physically valid [-1,1] range. PASSED.")

# ---------------------------------------------------------
# 6. modis_missing_pct sanity (0-100%, with monsoon spike expected)
# ---------------------------------------------------------
print("\nmodis_missing_pct stats:")
print(combined["modis_missing_pct"].describe())

bad_missing = combined[(combined["modis_missing_pct"] < 0) | (combined["modis_missing_pct"] > 100)]
if len(bad_missing) > 0:
    print(f"WARNING: {len(bad_missing)} rows have modis_missing_pct outside [0,100] range.")
else:
    print("modis_missing_pct within valid [0,100] range. PASSED.")

# ---------------------------------------------------------
# 7. Monsoon cloud-missingness check (playbook QA standard):
#    modis_missing_pct should spike to 30-70% during Jul-Aug,
#    and drop below 10% during winter/summer (Dec-Feb, Mar-May)
# ---------------------------------------------------------
monsoon_missing = combined[combined["month"].isin([7, 8])]["modis_missing_pct"].mean()
winter_missing = combined[combined["month"].isin([12, 1, 2])]["modis_missing_pct"].mean()
summer_missing = combined[combined["month"].isin([3, 4, 5])]["modis_missing_pct"].mean()

print(f"\nMean modis_missing_pct, monsoon (Jul-Aug): {monsoon_missing:.2f}%")
print(f"Mean modis_missing_pct, winter (Dec-Feb):   {winter_missing:.2f}%")
print(f"Mean modis_missing_pct, summer (Mar-May):   {summer_missing:.2f}%")

if 30 <= monsoon_missing <= 70:
    print("Monsoon cloud-missingness check PASSED (30-70% range, per playbook Section 10.1).")
else:
    print(f"WARNING: Monsoon missingness {monsoon_missing:.2f}% outside expected 30-70% range.")

if winter_missing < 10 and summer_missing < 10:
    print("Winter/summer low-missingness check PASSED (<10%, per playbook Section 10.1).")
else:
    print(f"WARNING: Winter ({winter_missing:.2f}%) or summer ({summer_missing:.2f}%) missingness >= 10%.")

# ---------------------------------------------------------
# 8. sar_failover_active flag (post-2015 only, per playbook Part 6.1)
# ---------------------------------------------------------
combined["sar_failover_active"] = (combined["modis_missing_pct"] > 30.0) & (combined["year"] >= 2015)
failover_count = combined["sar_failover_active"].sum()
failover_pre2015 = combined[(combined["year"] < 2015) & (combined["modis_missing_pct"] > 30.0)]
print(f"\nsar_failover_active=True count (post-2015, missing_pct>30%): {failover_count}")
print(f"Rows with missing_pct>30% but BEFORE 2015 (should be excluded from flag): {len(failover_pre2015)}")

# ---------------------------------------------------------
# 9. Save combined output
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
combined.to_csv(OUT_PATH, index=False)
print(f"\nSaved combined dataset: {OUT_PATH}")
print(f"Final shape: {combined.shape}")