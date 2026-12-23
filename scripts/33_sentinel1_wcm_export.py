"""
KAIROS-GEO-Omega — Pillar 1 (Calibration input 2/2 + inversion input)
Script: 33_sentinel1_wcm_export.py

Extracts cropland-masked Sentinel-1 VV/VH linear backscatter power AND
local incidence angle, per Taluka, per dekad, 2015-2024.

WHY A NEW EXTRACTION (not reusing sar_rvi_cropland from script 22):
  22_sentinel1_sar_export.py already extracts RVI (a ratio of VH/VV),
  but does NOT extract incidence angle. The WCM inversion requires
  incidence-angle normalization BEFORE fitting (playbook Part 2.2,
  step 1: gamma0 = sigma0_lin * cos^2(38) / cos^2(theta_i)), so raw
  VV/VH + angle are needed here, not the pre-computed RVI ratio.

  This script additionally outputs sar_rvi_cropland redundantly (for
  use as the WCM's V1=V2 vegetation-water-content proxy per playbook
  step 2) so the fitting script doesn't need to re-join script 22's
  output separately -- but the raw VV/VH/angle are the real payload.

Same dekad/mask/causal-window architecture as 22_sentinel1_sar_export.py.

Dispatches yearly ee.batch.Export.table.toDrive tasks (2015-2024, 10 years).
Output folder: kairos_sentinel1_wcm/

Zero-disruption: does not touch sentinel1_sar_combined.csv or any
existing script 22 output.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries
# ---------------------------------------------------------
GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Cropland mask (reused exactly from Part 2 / script 22)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)

# ---------------------------------------------------------
# 3. Dekad date-range helper (identical to script 22)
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
# 4. Sentinel-1 GRD collection (IW mode, VV+VH dual-pol)
#    'angle' band = local incidence angle in degrees, standard in
#    COPERNICUS/S1_GRD alongside VV/VH.
# ---------------------------------------------------------
S1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
    .filter(ee.Filter.eq("instrumentMode", "IW")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))

def extract_dekad_wcm(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)

    # Same +-8 day causal search window as script 22
    search_start = start.advance(-8, "day")
    search_end = end.advance(8, "day")
    s1_window = S1.filterDate(search_start, search_end).filter(
        ee.Filter.lte("system:time_start", end.millis())
    )

    collection_size = s1_window.size()

    def compute_bands():
        vv_lin = s1_window.select("VV").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean().rename("sar_vv_lin")
        vh_lin = s1_window.select("VH").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean().rename("sar_vh_lin")
        angle = s1_window.select("angle").mean().rename("sar_incidence_angle_deg")
        rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin)).rename("sar_rvi_cropland")

        stack = ee.Image.cat([vv_lin, vh_lin, angle, rvi])
        return stack.updateMask(cropland_mask)

    # Null-safe fallback: fully masked image if no scenes in window
    result_image = ee.Image(ee.Algorithms.If(
        collection_size.gt(0),
        compute_bands(),
        ee.Image.constant(0).rename("sar_vv_lin")
            .addBands(ee.Image.constant(0).rename("sar_vh_lin"))
            .addBands(ee.Image.constant(0).rename("sar_incidence_angle_deg"))
            .addBands(ee.Image.constant(0).rename("sar_rvi_cropland"))
            .selfMask()
    ))

    reduced = result_image.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=30,
        tileScale=4
    )

    return reduced.map(lambda f: f.set({
        "year": year, "month": month, "dekad": dekad
    }))

# ---------------------------------------------------------
# 5. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad_wcm(year, month, dekad))

    merged = all_dekads[0]
    for fc in all_dekads[1:]:
        merged = merged.merge(fc)
    return merged

# ---------------------------------------------------------
# 6. Dispatch yearly export tasks (2015-2024, 10 years)
# ---------------------------------------------------------
# TEST FIRST with a single year before running the full range:
START_YEAR = 2015
END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_s1wcm_{year}",
        folder="kairos_sentinel1_wcm",
        fileNamePrefix=f"s1_wcm_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress with scripts/34_check_wcm_tasks.py")