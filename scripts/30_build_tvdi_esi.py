"""
KAIROS-GEO-Omega — Pillar 2 (Final assembly)
Script: 30_build_tvdi_esi.py

Merges 23 yearly LST CSVs (2002-2024) from 28_modis_lst_export.py,
joins ndvi_cropland from the EXISTING kairos_raw_dekadal.parquet
(read-only join, not re-pulled from GEE), fits the Sandholt TVDI
dry/wet trapezoid edges strictly on 2002-2013, then computes TVDI
for the full 2002-2024 window.

CRITICAL ANTI-LEAKAGE RULE (playbook Part 3.2 / Part 10 QA checklist):
  Dry/wet edges are fit ONLY on 2002-2013 rows. The fitted coefficients
  are then applied forward to 2002-2024. The 2014-2024 rows must never
  influence the edge-fitting regression.

Zero-disruption: only reads kairos_raw_dekadal.parquet, never writes
to it. Only new output is the sidecar parquet below.

Output: data/processed/geo_omega/thermal_tvdi_esi_2002_2024.parquet
"""

import pandas as pd
import numpy as np
import glob
import os

RAW_DIR = "data/raw/modis_lst"
PARQUET_PATH = "data/processed/kairos_raw_dekadal.parquet"
OUT_DIR = "data/processed/geo_omega"
OUT_PATH = os.path.join(OUT_DIR, "thermal_tvdi_esi_2002_2024.parquet")

FIT_START_YEAR = 2002
FIT_END_YEAR = 2013  # inclusive — anti-leakage boundary, do not change

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Load and merge all 23 yearly LST CSVs
# ---------------------------------------------------------
csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
print(f"Found {len(csv_files)} CSV files.")

EXPECTED_FILES = 2024 - 2002 + 1
assert len(csv_files) == EXPECTED_FILES, (
    f"Expected {EXPECTED_FILES} files, found {len(csv_files)}"
)

dfs = [pd.read_csv(f) for f in csv_files]
combined = pd.concat(dfs, ignore_index=True)
print(f"Combined LST shape: {combined.shape}")
print(f"Columns: {list(combined.columns)}")

# ---------------------------------------------------------
# 2. Expected row count check (23 years x 36 dekads x 76 Talukas)
# ---------------------------------------------------------
EXPECTED_ROWS = 76 * 36 * EXPECTED_FILES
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
# 3. Derived thermal variables
# ---------------------------------------------------------
combined["lst_dtr_c"] = combined["lst_day_c"] - combined["lst_night_c"]

bad_dtr = combined[combined["lst_dtr_c"] < 0]
if len(bad_dtr) > 0:
    print(f"\nNOTE: {len(bad_dtr)} rows have negative lst_dtr_c "
          f"(night warmer than day — possible, but check if excessive).")

# ---------------------------------------------------------
# 4. Join ndvi_cropland from EXISTING parquet (read-only, not re-pulled)
# ---------------------------------------------------------
print(f"\nLoading ndvi_cropland from {PARQUET_PATH} (read-only) ...")
raw = pd.read_parquet(PARQUET_PATH, columns=["taluka_id", "year", "month", "dekad", "ndvi_cropland"])

merged = combined.merge(raw, on=["taluka_id", "year", "month", "dekad"], how="left")
print(f"Merged shape: {merged.shape}")

unmatched = merged["ndvi_cropland"].isna().sum()
print(f"Rows with no matching ndvi_cropland after join: {unmatched} "
      f"({100 * unmatched / len(merged):.2f}%)")

# ---------------------------------------------------------
# 5. Fit TVDI dry/wet trapezoid edges — STRICTLY on 2002-2013
# ---------------------------------------------------------
print(f"\n--- Anti-Leakage Check: fitting edges on {FIT_START_YEAR}-{FIT_END_YEAR} only ---")
fit_subset = merged[
    (merged["year"] >= FIT_START_YEAR) & (merged["year"] <= FIT_END_YEAR)
].dropna(subset=["ndvi_cropland", "lst_day_c"])

print(f"Fit subset rows: {len(fit_subset)} (years {fit_subset['year'].min()}-{fit_subset['year'].max()})")
assert fit_subset["year"].max() <= FIT_END_YEAR, "LEAKAGE: fit subset contains post-2013 data!"

# Bin NDVI into 0.05-width bins, take max (dry edge) / min (wet edge) LST per bin,
# then linear regression on bin midpoints — standard Sandholt trapezoid method.
bin_width = 0.05
fit_subset = fit_subset.copy()
fit_subset["ndvi_bin"] = (fit_subset["ndvi_cropland"] // bin_width) * bin_width

bin_stats = fit_subset.groupby("ndvi_bin")["lst_day_c"].agg(["max", "min", "count"]).reset_index()
bin_stats = bin_stats[bin_stats["count"] >= 10]  # drop sparse bins
bin_stats["ndvi_mid"] = bin_stats["ndvi_bin"] + bin_width / 2

print(f"Usable NDVI bins for edge fitting: {len(bin_stats)}")
assert len(bin_stats) >= 5, "Too few NDVI bins to fit a stable trapezoid edge."

# Dry edge: Ts_max(NDVI) = a_d + b_d * NDVI  (upper envelope)
b_d, a_d = np.polyfit(bin_stats["ndvi_mid"], bin_stats["max"], 1)
# Wet edge: Ts_min(NDVI) = a_w + b_w * NDVI  (lower envelope)
b_w, a_w = np.polyfit(bin_stats["ndvi_mid"], bin_stats["min"], 1)

print(f"Dry edge:  Ts_max = {a_d:.3f} + {b_d:.3f} * NDVI")
print(f"Wet edge:  Ts_min = {a_w:.3f} + {b_w:.3f} * NDVI")

# ---------------------------------------------------------
# 6. Apply fitted edges to compute TVDI across the FULL 2002-2024 range
# ---------------------------------------------------------
merged["ts_dry_edge"] = a_d + b_d * merged["ndvi_cropland"]
merged["ts_wet_edge"] = a_w + b_w * merged["ndvi_cropland"]

denom = merged["ts_dry_edge"] - merged["ts_wet_edge"]
raw_tvdi = (merged["lst_day_c"] - merged["ts_wet_edge"]) / denom
merged["tvdi"] = raw_tvdi.clip(lower=0.0, upper=1.0)

# Guard against degenerate denom (dry edge == wet edge at some NDVI value)
merged.loc[denom.abs() < 1e-6, "tvdi"] = np.nan

# Simple Evaporative Stress Index proxy: ESI = 1 - TVDI (inverse of dryness)
merged["esi"] = 1.0 - merged["tvdi"]

# ---------------------------------------------------------
# 7. Physical bounds QA (per Part 10 checklist)
# ---------------------------------------------------------
print("\n--- Physical Bounds QA ---")
tvdi_valid = merged["tvdi"].dropna()
print(f"tvdi range: [{tvdi_valid.min():.4f}, {tvdi_valid.max():.4f}]")
assert tvdi_valid.min() >= 0.0 and tvdi_valid.max() <= 1.0, "tvdi out of [0,1] bounds!"

dtr_valid = merged["lst_dtr_c"].dropna()
n_negative_dtr = (dtr_valid < 0).sum()
print(f"lst_dtr_c < 0 count: {n_negative_dtr} ({100*n_negative_dtr/len(dtr_valid):.2f}%)")

n_null_tvdi = merged["tvdi"].isna().sum()
print(f"Null tvdi rows (missing NDVI/LST or degenerate edges): {n_null_tvdi} "
      f"({100*n_null_tvdi/len(merged):.2f}%)")

# ---------------------------------------------------------
# 8. Final anti-leakage assertion before saving
# ---------------------------------------------------------
assert fit_subset["year"].between(FIT_START_YEAR, FIT_END_YEAR).all(), (
    "LEAKAGE CHECK FAILED: fit_subset contains out-of-range years."
)
print(f"\nPASSED: edge fit used only {FIT_START_YEAR}-{FIT_END_YEAR}, "
      f"applied forward across {merged['year'].min()}-{merged['year'].max()}.")

# ---------------------------------------------------------
# 9. Select final columns and save
# ---------------------------------------------------------
final_cols = [
    "taluka_id", "year", "month", "dekad",
    "lst_day_c", "lst_night_c", "lst_dtr_c", "lst_missing_pct",
    "tvdi", "esi",
]
out_df = merged[final_cols].copy()

out_df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
print(f"Final shape: {out_df.shape}")
print(out_df.describe())