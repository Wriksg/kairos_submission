"""
PROJECT KAIROS - Part 4: Merge & Validate ERA5-Land Dekadal Data
Script: 16_merge_era5.py

Merges 44 yearly CSVs (1981-2024) into one combined ERA5-Land dataset,
then runs QA checks per the master architecture doc's Part 10.1 standard:
- pet_mm >= 0 for 100% of rows
- td_c <= tmean_c <= tmax_c for 100% of rows

Output: data/processed/era5_dekadal_combined.csv
"""

import pandas as pd
import glob
import os

RAW_DIR = "../data/raw/era5_dekadal"
OUT_PATH = "../data/processed/era5_dekadal_combined.csv"

# ---------------------------------------------------------
# 1. Load and merge all 44 yearly CSVs
# ---------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
print(f"Found {len(csv_files)} CSV files.")

assert len(csv_files) == 44, f"Expected 44 files, found {len(csv_files)}"

dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    dfs.append(df)

combined = pd.concat(dfs, ignore_index=True)
print(f"Combined shape: {combined.shape}")
print(f"Columns: {list(combined.columns)}")

# ---------------------------------------------------------
# 2. Expected row count check
# ---------------------------------------------------------
EXPECTED_ROWS = 76 * 36 * 44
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

# ---------------------------------------------------------
# 4. Unique taluka_id check
# ---------------------------------------------------------
n_talukas = combined["taluka_id"].nunique() if "taluka_id" in combined.columns else None
print(f"\nUnique taluka_ids: {n_talukas}")
if n_talukas != 76:
    print(f"WARNING: expected 76 unique taluka_ids, found {n_talukas}")

# ---------------------------------------------------------
# 5. pet_mm >= 0 check (mandatory per playbook Section 5.1)
# ---------------------------------------------------------
print("\npet_mm stats:")
print(combined["pet_mm"].describe())

bad_pet = combined[combined["pet_mm"] < 0]
if len(bad_pet) > 0:
    print(f"WARNING: {len(bad_pet)} rows have negative pet_mm — abs() conversion may be missing.")
else:
    print("pet_mm all non-negative. PASSED.")

# ---------------------------------------------------------
# 6. td_c <= tmean_c <= tmax_c check (mandatory per playbook)
# ---------------------------------------------------------
bad_temp_order = combined[~((combined["td_c"] <= combined["tmean_c"]) &
                             (combined["tmean_c"] <= combined["tmax_c"]))]
if len(bad_temp_order) > 0:
    print(f"\nWARNING: {len(bad_temp_order)} rows violate td_c <= tmean_c <= tmax_c")
    print(bad_temp_order[["taluka_id", "year", "month", "dekad", "td_c", "tmean_c", "tmax_c"]].head(10))
else:
    print("\ntd_c <= tmean_c <= tmax_c holds for 100% of rows. PASSED.")

# ---------------------------------------------------------
# 7. Soil moisture sanity (sm_rz_m3m3 should be between 0 and ~0.6 physically)
# ---------------------------------------------------------
print("\nsm_rz_m3m3 stats:")
print(combined["sm_rz_m3m3"].describe())

bad_sm = combined[(combined["sm_rz_m3m3"] < 0) | (combined["sm_rz_m3m3"] > 1)]
if len(bad_sm) > 0:
    print(f"WARNING: {len(bad_sm)} rows have sm_rz_m3m3 outside physically plausible [0,1] range.")
else:
    print("sm_rz_m3m3 within plausible range. PASSED.")

# ---------------------------------------------------------
# 8. Seasonal sanity: summer (Apr-Jun) should be hotter than winter (Dec-Jan)
# ---------------------------------------------------------
summer_tmax = combined[combined["month"].isin([4, 5, 6])]["tmax_c"].mean()
winter_tmax = combined[combined["month"].isin([12, 1])]["tmax_c"].mean()
print(f"\nMean tmax_c, summer (Apr-Jun): {summer_tmax:.2f} C")
print(f"Mean tmax_c, winter (Dec-Jan): {winter_tmax:.2f} C")
if summer_tmax > winter_tmax:
    print("Seasonal temperature check PASSED (summer hotter than winter, as expected).")
else:
    print("WARNING: Seasonal temperature check FAILED — investigate date/dekad logic.")

# ---------------------------------------------------------
# 9. Save combined output
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
combined.to_csv(OUT_PATH, index=False)
print(f"\nSaved combined dataset: {OUT_PATH}")
print(f"Final shape: {combined.shape}")