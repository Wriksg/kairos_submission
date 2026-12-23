"""
KAIROS-GEO-Omega — Pillar 1 (Calibration input 1/2)
Script: 31_era5_layer1_calibration_export.py

Extracts PURE ERA5-Land volumetric_soil_water_layer_1 (0-7cm topsoil),
dekadal, per Taluka, for 2015-2016 ONLY.

WHY A NEW EXTRACTION (not reusing sm_rz_m3m3):
  The existing kairos_raw_dekadal.parquet column 'sm_rz_m3m3' is a
  WEIGHTED BLEND: 0.25 * layer_1 + 0.75 * layer_2 (see 14_era5_dekadal_export.py).
  That is root-zone moisture, not topsoil. The WCM calibration in the
  playbook (Part 2.2, step 3) explicitly requires PURE layer_1 (0-7cm) as
  the regression target, because Sentinel-1 backscatter senses only the
  top few cm of soil. Using the blended column would bias the fit toward
  deeper moisture than what SAR actually observes.

Scope: 2015-2016 only (the WCM calibration window), NOT the full
2002-2024 range — this keeps the new extraction small and fast.

Zero-disruption: does not touch kairos_raw_dekadal.parquet. This is a
new, separate calibration-only dataset.

Output folder: kairos_era5_layer1_calib/
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries (read-only)
# ---------------------------------------------------------
GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Dekad date-range helper (identical to all prior parts)
# ---------------------------------------------------------
def get_dekad_range(year, month, dekad):
    start_day = 1 if dekad == 1 else (11 if dekad == 2 else 21)
    start = ee.Date.fromYMD(year, month, start_day)
    if dekad < 3:
        end = start.advance(10, "day")
    else:
        end = ee.Date.fromYMD(year, month, 1).advance(1, "month")
    return start, end

# ---------------------------------------------------------
# 3. Extract pure layer_1 per dekad
# ---------------------------------------------------------
def extract_dekad_layer1(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end)

    layer1_mean = era5.select("volumetric_soil_water_layer_1").mean().rename("sm_layer1_m3m3")

    reduced = layer1_mean.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=1000,
        tileScale=4
    )

    return reduced.map(lambda f: f.set({"year": year, "month": month, "dekad": dekad}))

# ---------------------------------------------------------
# 4. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad_layer1(year, month, dekad))
    merged = ee.FeatureCollection(all_dekads).flatten()
    return merged

# ---------------------------------------------------------
# 5. Dispatch export tasks — 2015-2016 ONLY (calibration window)
# ---------------------------------------------------------
START_YEAR = 2015
END_YEAR = 2016

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks (calibration window only)...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_era5_layer1_{year}",
        folder="kairos_era5_layer1_calib",
        fileNamePrefix=f"era5_layer1_calib_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress with scripts/32_check_layer1_tasks.py")