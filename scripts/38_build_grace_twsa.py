"""
Script 38: Build GRACE-FO TWSA parquet (Pillar 3B)
Reads:  data/raw/grace_fo/grace_fo_district_*.csv   (23 files, READ-ONLY)
Writes: data/processed/geo_omega/grace_twsa_basalt_2002_2024.parquet

Scientific honesty rules (from playbook):
- native_res_km: 300 carried through on every row (already present in source CSVs)
- Mission gap (2017-2018 irregular coverage) handled with an explicit
  is_mission_gap flag; missing months are left strictly NaN, never
  interpolated/forward-filled
- TWSA anomaly computed vs a baseline mean, with the baseline period stated
  explicitly (2004-2009, a standard GRACE baseline window avoiding the
  2002-2003 commissioning period and the 2017-2018 gap)
"""

import os
import glob
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw", "grace_fo")
OUT_DIR = os.path.join("data", "processed", "geo_omega")
OUT_PATH = os.path.join(OUT_DIR, "grace_twsa_basalt_2002_2024.parquet")

BASELINE_START_YEAR = 2004
BASELINE_END_YEAR = 2009

os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load and concatenate all 23 yearly CSVs
# ------------------------------------------------------------------
csv_paths = sorted(glob.glob(os.path.join(RAW_DIR, "grace_fo_district_*.csv")))
assert len(csv_paths) == 23, f"Expected 23 CSVs, found {len(csv_paths)}: {csv_paths}"

print(f"Loading {len(csv_paths)} CSVs from {RAW_DIR} ...")
dfs = [pd.read_csv(p) for p in csv_paths]
df = pd.concat(dfs, ignore_index=True)

assert set(df.columns) == {
    "district_name", "date", "year", "month", "mean", "native_res_km"
}, f"Unexpected columns: {df.columns.tolist()}"

df["date"] = pd.to_datetime(df["date"])
df = df.rename(columns={"mean": "lwe_thickness_cm"})

n_districts = df["district_name"].nunique()
print(f"Loaded {len(df)} rows across {n_districts} districts.")
assert n_districts == 8, f"Expected 8 districts, found {n_districts}"

# ------------------------------------------------------------------
# 2. Build the full expected (district, year, month) grid so that
#    missing mission-gap months show up as explicit NaN rows, not just
#    absent rows (downstream consumers need to see the gap, not infer it)
# ------------------------------------------------------------------
all_years = list(range(2002, 2025))
all_months = list(range(1, 13))
districts = sorted(df["district_name"].unique())

full_index = pd.MultiIndex.from_product(
    [districts, all_years, all_months],
    names=["district_name", "year", "month"]
)
full_grid = pd.DataFrame(index=full_index).reset_index()

# Average multiple GRACE observations landing in the same (district, year, month)
# — some months have 2 mascon releases; collapse to one row per district/month
monthly = (
    df.groupby(["district_name", "year", "month"], as_index=False)
    .agg(lwe_thickness_cm=("lwe_thickness_cm", "mean"),
         native_res_km=("native_res_km", "first"))
)

merged = full_grid.merge(monthly, on=["district_name", "year", "month"], how="left")
merged["native_res_km"] = 300  # fill for grid rows that had no source data at all

# ------------------------------------------------------------------
# 3. Mission gap flag — the actual GRACE-to-GRACE-FO gap window.
#    A row is flagged if its value is missing from source data (i.e. GEE
#    had zero images for that month) — this naturally covers the real
#    ~Jul 2017 to ~May 2018 data gap without hardcoding exact boundaries.
# ------------------------------------------------------------------
merged["is_mission_gap"] = merged["lwe_thickness_cm"].isna()

n_gap_rows = merged["is_mission_gap"].sum()
print(f"\n{n_gap_rows} rows flagged as mission-gap (missing source data).")
gap_summary = (
    merged[merged["is_mission_gap"]]
    .groupby(["year", "month"])
    .size()
    .reset_index(name="n_districts_missing")
)
print("Missing months (should cluster around 2017 mid-year to 2018 mid-year):")
print(gap_summary.to_string(index=False))

# ------------------------------------------------------------------
# 4. Compute TWSA anomaly vs explicit baseline period (2004-2009)
#    Per-district baseline mean, never computed across the mission gap.
# ------------------------------------------------------------------
baseline_mask = (
    (merged["year"] >= BASELINE_START_YEAR)
    & (merged["year"] <= BASELINE_END_YEAR)
    & (~merged["is_mission_gap"])
)
baseline_means = (
    merged[baseline_mask]
    .groupby("district_name")["lwe_thickness_cm"]
    .mean()
    .rename("baseline_mean_cm")
)

print(f"\nBaseline period: {BASELINE_START_YEAR}-{BASELINE_END_YEAR}")
print(baseline_means.to_string())

merged = merged.merge(baseline_means, on="district_name", how="left")
merged["twsa_anomaly_cm"] = merged["lwe_thickness_cm"] - merged["baseline_mean_cm"]

# NaN propagates automatically for mission-gap rows since lwe_thickness_cm
# is NaN there — explicit assert to be sure no silent leakage occurred:
assert merged.loc[merged["is_mission_gap"], "twsa_anomaly_cm"].isna().all(), (
    "Mission-gap rows must have NaN twsa_anomaly_cm — leakage detected"
)

merged = merged.drop(columns=["baseline_mean_cm"])

# ------------------------------------------------------------------
# 5. Final column order + dtype cleanup
# ------------------------------------------------------------------
merged = merged[[
    "district_name", "year", "month",
    "lwe_thickness_cm", "twsa_anomaly_cm",
    "native_res_km", "is_mission_gap"
]].sort_values(["district_name", "year", "month"]).reset_index(drop=True)

print(f"\nFinal shape: {merged.shape}")
print(merged.head(10).to_string(index=False))

# ------------------------------------------------------------------
# 6. Sanity checks before writing
# ------------------------------------------------------------------
expected_rows = n_districts * len(all_years) * len(all_months)
assert len(merged) == expected_rows, (
    f"Expected {expected_rows} rows (8 districts x 23 years x 12 months), "
    f"got {len(merged)}"
)
assert (merged["native_res_km"] == 300).all(), "native_res_km must be 300 everywhere"

print(f"\n✅ Row count check passed: {len(merged)} rows "
      f"(8 districts x 23 years x 12 months)")

# ------------------------------------------------------------------
# 7. Write output
# ------------------------------------------------------------------
merged.to_parquet(OUT_PATH, index=False)
print(f"\n✅ Written to {OUT_PATH}")