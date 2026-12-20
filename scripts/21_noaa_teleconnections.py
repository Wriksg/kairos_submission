"""
PROJECT KAIROS - Part 7b: NOAA ONI/DMI Teleconnections (1981-2024)
Script: 21_noaa_teleconnections.py

Downloads ONI (Nino 3.4) and DMI (Indian Ocean Dipole) monthly indices
from NOAA, then maps each monthly value causally to the 3 dekads of that
month (using the latest published monthly value <= t, zero forward
interpolation, per playbook Section 8.1).

Output: data/processed/noaa_teleconnections_dekadal.csv
"""

import requests
import pandas as pd
import os

# ---------------------------------------------------------
# 1. Download ONI (Nino 3.4) from NOAA CPC
# ---------------------------------------------------------
ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
DMI_URL = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"

os.makedirs("../data/raw/noaa", exist_ok=True)

print("Downloading ONI data...")
oni_resp = requests.get(ONI_URL, timeout=30)
oni_resp.raise_for_status()
with open("../data/raw/noaa/oni_raw.txt", "w") as f:
    f.write(oni_resp.text)
print(f"  Saved {len(oni_resp.text)} bytes")

print("Downloading DMI data...")
dmi_resp = requests.get(DMI_URL, timeout=30)
dmi_resp.raise_for_status()
with open("../data/raw/noaa/dmi_raw.txt", "w") as f:
    f.write(dmi_resp.text)
print(f"  Saved {len(dmi_resp.text)} bytes")

# ---------------------------------------------------------
# 2. Parse ONI (format: SEAS YR TOTAL ANOM, 3-month running means)
# ---------------------------------------------------------
oni_lines = oni_resp.text.strip().split("\n")[1:]  # skip header
oni_records = []
for line in oni_lines:
    parts = line.split()
    if len(parts) < 4:
        continue
    season, year, total, anom = parts[0], int(parts[1]), float(parts[2]), float(parts[3])
    oni_records.append({"season": season, "year": year, "oni_nino34": anom})

oni_df = pd.DataFrame(oni_records)

# ONI seasons are 3-month running means labeled by center month (DJF, JFM, FMA...)
# Map each season label to its center month number
season_to_month = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12
}
oni_df["month"] = oni_df["season"].map(season_to_month)
oni_df = oni_df[["year", "month", "oni_nino34"]].dropna()

print(f"\nParsed {len(oni_df)} ONI monthly records.")
print(oni_df.head())

# ---------------------------------------------------------
# 3. Parse DMI (format: YEAR JAN FEB MAR ... DEC, one row per year)
# ---------------------------------------------------------
dmi_lines = dmi_resp.text.strip().split("\n")
dmi_records = []
for line in dmi_lines:
    parts = line.split()
    if len(parts) != 13:
        continue
    try:
        year = int(parts[0])
    except ValueError:
        continue
    if year < 1870 or year > 2030:
        continue
    for month_idx, val in enumerate(parts[1:], start=1):
        val = float(val)
        if val < -90:  # NOAA missing-value sentinel (e.g. -9999)
            continue
        dmi_records.append({"year": year, "month": month_idx, "iod_dmi": val})

dmi_df = pd.DataFrame(dmi_records)
print(f"\nParsed {len(dmi_df)} DMI monthly records.")
print(dmi_df.head())

# ---------------------------------------------------------
# 4. Merge ONI + DMI on (year, month)
# ---------------------------------------------------------
monthly = oni_df.merge(dmi_df, on=["year", "month"], how="inner")
print(f"\nMerged monthly records: {len(monthly)}")

# ---------------------------------------------------------
# 5. Expand to dekads: map each monthly value to its 3 dekads,
#    causally (the published monthly value is assigned to all 3
#    dekads of that same month - zero forward interpolation, since
#    ONI/DMI are already backward-looking monthly aggregates)
# ---------------------------------------------------------
dekad_records = []
for _, row in monthly.iterrows():
    for dekad in [1, 2, 3]:
        dekad_records.append({
            "year": int(row["year"]),
            "month": int(row["month"]),
            "dekad": dekad,
            "oni_nino34": row["oni_nino34"],
            "iod_dmi": row["iod_dmi"]
        })

dekadal_df = pd.DataFrame(dekad_records)

# ---------------------------------------------------------
# 6. Filter to project range (1981-2024) and sanity check
# ---------------------------------------------------------
dekadal_df = dekadal_df[(dekadal_df["year"] >= 1981) & (dekadal_df["year"] <= 2024)]
dekadal_df = dekadal_df.sort_values(["year", "month", "dekad"]).reset_index(drop=True)

print(f"\nFinal dekadal records (1981-2024): {len(dekadal_df)}")
expected = 44 * 36
print(f"Expected (44 years x 36 dekads): {expected}")

if len(dekadal_df) != expected:
    print(f"WARNING: count mismatch ({len(dekadal_df) - expected:+d}). Check for missing months/years in source data.")

print("\noni_nino34 stats:")
print(dekadal_df["oni_nino34"].describe())
print("\niod_dmi stats:")
print(dekadal_df["iod_dmi"].describe())

# ---------------------------------------------------------
# 7. Save output
# ---------------------------------------------------------
os.makedirs("../data/processed", exist_ok=True)
dekadal_df.to_csv("../data/processed/noaa_teleconnections_dekadal.csv", index=False)
print(f"\nSaved: data/processed/noaa_teleconnections_dekadal.csv ({len(dekadal_df)} rows)")