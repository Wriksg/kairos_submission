"""
PROJECT KAIROS - Part 3: Merge & Validate CHIRPS Dekadal Data
Script: 13_merge_chirps.py

Merges 44 yearly CSVs (1981-2024) into one combined CHIRPS dataset,
then runs QA checks matching the standard set in Parts 1/2/10.

Output: data/processed/chirps_dekadal_combined.csv
"""

import pandas as pd
import glob
import os

RAW_DIR = "../data/raw/chirps_dekadal"
OUT_PATH = "../data/processed/chirps_dekadal_combined.csv"

# ---------------------------------------------------------
# 1. Load and merge all 44 yearly CSVs
# ---------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "chirps_dekadal_*.csv")))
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
# 76 Talukas x 36 dekads x 44 years = 120,384 rows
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
    else:
        print("All years individually correct — mismatch may be from duplicate taluka_ids or merge overlap.")

# ---------------------------------------------------------
# 3. NaN check (your own QA bar from Part 10's playbook: zero NaNs expected)
# ---------------------------------------------------------
print("\nNaN check per column:")
nan_counts = combined.isna().sum()
print(nan_counts[nan_counts > 0] if nan_counts.sum() > 0 else "No NaNs found.")

# ---------------------------------------------------------
# 4. Unique taluka_id check (should be exactly 76)
# ---------------------------------------------------------
n_talukas = combined["taluka_id"].nunique() if "taluka_id" in combined.columns else None
print(f"\nUnique taluka_ids: {n_talukas}")
if n_talukas != 76:
    print(f"WARNING: expected 76 unique taluka_ids, found {n_talukas}")

# ---------------------------------------------------------
# 5. Physical sanity checks
# ---------------------------------------------------------
print("\nrain_mm stats:")
print(combined["rain_mm"].describe())

print("\ndry_days stats:")
print(combined["dry_days"].describe())

# dry_days should never exceed the dekad's actual day count:
# dekad 1 & 2 = 10 days max; dekad 3 = up to 11 days (31-day months)
def max_days_for_dekad(row):
    if row["dekad"] in (1, 2):
        return 10
    # dekad 3: depends on month length
    if row["month"] in (1, 3, 5, 7, 8, 10, 12):
        return 11
    elif row["month"] == 2:
        return 9  # covers leap years safely (Feb 21-29 max)
    else:
        return 10  # 30-day months: Apr, Jun, Sep, Nov

combined["_max_valid_dry_days"] = combined.apply(max_days_for_dekad, axis=1)
bad_dry_days = combined[combined["dry_days"] > combined["_max_valid_dry_days"]]
combined.drop(columns=["_max_valid_dry_days"], inplace=True)
if len(bad_dry_days) > 0:
    print(f"WARNING: {len(bad_dry_days)} rows have dry_days > 10 (impossible for a dekad)")
else:
    print("dry_days all within valid range (<=10).")

# rain_mm should never be negative
bad_rain = combined[combined["rain_mm"] < 0]
if len(bad_rain) > 0:
    print(f"WARNING: {len(bad_rain)} rows have negative rain_mm")
else:
    print("rain_mm all non-negative.")

# Monsoon sanity: July-August (month 7,8) should show higher mean rain_mm
# than Dec-Jan (month 12,1) for a Marathwada rain-shadow climate
monsoon = combined[combined["month"].isin([7, 8])]["rain_mm"].mean()
dry_season = combined[combined["month"].isin([12, 1])]["rain_mm"].mean()
print(f"\nMean rain_mm, monsoon (Jul-Aug): {monsoon:.2f} mm")
print(f"Mean rain_mm, dry season (Dec-Jan): {dry_season:.2f} mm")
if monsoon > dry_season:
    print("Monsoon seasonality check PASSED (monsoon wetter than winter, as expected).")
else:
    print("WARNING: Monsoon seasonality check FAILED — investigate date/dekad logic.")

# ---------------------------------------------------------
# 6. Save combined output
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
combined.to_csv(OUT_PATH, index=False)
print(f"\nSaved combined dataset: {OUT_PATH}")
print(f"Final shape: {combined.shape}")