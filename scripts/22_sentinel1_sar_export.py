"""
PROJECT KAIROS - Part 6a: Sentinel-1 SAR Cloud-Failover Pipeline (2015-2024)
Script: 22_sentinel1_sar_export.py

Extracts cropland-masked Radar Vegetation Index (RVI) per Taluka, per dekad,
from COPERNICUS/S1_GRD (IW mode, VV/VH dual-pol). Tagged explicitly as a
post-2015 diagnostic layer per playbook Section 9.1 (Sentinel-1A launched
2014, so this must never be merged into 2002-2013 ML training).

RVI = 4 * sigma0_VH_linear / (sigma0_VV_linear + sigma0_VH_linear)

Dispatches yearly ee.batch.Export.table.toDrive tasks (2015-2024, 10 years).
Output folder: kairos_sentinel1_sar/
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries
# ---------------------------------------------------------
GEOJSON_PATH = "../data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Cropland mask (reused from Part 2)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)

# ---------------------------------------------------------
# 3. Dekad date-range helper (same as Parts 3/4/5)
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
# ---------------------------------------------------------
S1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
    .filter(ee.Filter.eq("instrumentMode", "IW")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")) \
    .filterBounds(talukas.geometry())

def extract_dekad_sar(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)

    # Causal trailing window: 8 days before dekad start through
    # the exact dekad end timestamp (inclusive).
    search_start = start.advance(-8, "day")
    search_end = end.advance(1, "millisecond")
    s1_window = S1.filterDate(search_start, search_end)

    collection_size = s1_window.size()

    def compute_rvi():
        # Convert dB to linear power, average across all scenes in window
        vv_lin = s1_window.select("VV").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean()
        vh_lin = s1_window.select("VH").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean()
        rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin)).rename("sar_rvi_cropland")
        return rvi.updateMask(cropland_mask)

    # Null-safe fallback: if no S1 scenes found, return a fully masked image
    # (produces NaN on reduceRegions, not a crash)
    rvi_image = ee.Image(ee.Algorithms.If(
        collection_size.gt(0),
        compute_rvi(),
        ee.Image.constant(0).rename("sar_rvi_cropland").selfMask()
    ))

    reduced = rvi_image.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=30,
        tileScale=4
    )

    def add_provenance(f):
        local_scenes = s1_window.filterBounds(f.geometry())
        return f.set({
            "year": year,
            "month": month,
            "dekad": dekad,
            "post_2015_diagnostic": True,
            "scene_count": local_scenes.size(),
            "window_start": search_start.format("YYYY-MM-dd"),
            "window_end_inclusive": end.format("YYYY-MM-dd")
        })

    return reduced.map(add_provenance)

# ---------------------------------------------------------
# 5. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad_sar(year, month, dekad))

    merged = all_dekads[0]
    for fc in all_dekads[1:]:
        merged = merged.merge(fc)
    return merged

# ---------------------------------------------------------
# 6. Dispatch yearly export tasks (2015-2024, 10 years)
# ---------------------------------------------------------
# TEST FIRST with a single year:
START_YEAR = 2015
END_YEAR = 2024

# Once the single-year test succeeds, change to:
# START_YEAR = 2015
# END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_s1sar_{year}",
        folder="kairos_sentinel1_sar",
        fileNamePrefix=f"s1_sar_rvi_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress with scripts/23_check_sar_tasks.py")