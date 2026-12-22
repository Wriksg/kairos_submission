"""
KAIROS-GEO-Omega — Pillar 2 (Part 1/2)
Script: 28_modis_lst_export.py

Extracts cropland-masked MODIS Land Surface Temperature (LST) per Taluka,
per dekad, from MOD11A2 (Terra, ~10:30 AM overpass) and MYD11A2 (Aqua,
~1:30 PM overpass), 2002-2024. Both are 8-day composites at 1km.

Follows the exact dekad/mask/causal-window architecture of
17_modis_ndvi_export.py so LST dekads align with ndvi_cropland dekads
already in kairos_raw_dekadal.parquet.

Variables exported (per dekad, per taluka):
  lst_day_c    - daytime skin temperature (deg C), QC-filtered
  lst_night_c  - nighttime skin temperature (deg C), QC-filtered
  lst_missing_pct - audit of QC-passing cropland pixel coverage

Dispatches yearly ee.batch.Export.table.toDrive tasks.
Output folder: kairos_modis_lst/

Zero-disruption: does not touch kairos_raw_dekadal.parquet or any
existing geojson. Pure GEE export to Drive; local merge happens in
30_build_tvdi_esi.py from the downloaded CSVs.

NOTE: Set START_YEAR/END_YEAR to a single year first (e.g. 2023/2023)
for a test run before dispatching the full 2002-2024 range, same as
the Part 5 NDVI pipeline.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries (same local-fallback pattern as other parts)
# ---------------------------------------------------------
GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Cropland mask (reused exactly from Part 2 / Part 5)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)

# ---------------------------------------------------------
# 3. Dekad date-range helper (identical to Part 3/4/5)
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
# 4. MODIS LST collections (Terra + Aqua, merged)
#    MOD11A2 = Terra (day ~10:30am), MYD11A2 = Aqua (day ~1:30pm)
#    Both are 8-day composites, 1km, bands:
#      LST_Day_1km, QC_Day, LST_Night_1km, QC_Night
#    QC bits 0-1: 00=good, 01=good-other-method -> both acceptable (<=1)
#                 10/11 = not produced / cloud -> excluded
# ---------------------------------------------------------
MODIS_LST = ee.ImageCollection("MODIS/061/MOD11A2").merge(
    ee.ImageCollection("MODIS/061/MYD11A2")
)

def qc_mask(qc_band):
    # Extract bits 0-1 (mandatory QA flag) via bitwise AND with 0b11
    return qc_band.bitwiseAnd(3).lte(1)

def extract_dekad_lst(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)

    # Same widened +-8 day causal search window as Part 5 (handles 8-day
    # composite cycle drift relative to calendar dekad boundaries).
    # Causality preserved: only composites with system:time_start <= end used.
    search_start = start.advance(-8, "day")
    search_end = end.advance(8, "day")
    lst_window = MODIS_LST.filterDate(search_start, search_end).filter(
        ee.Filter.lte("system:time_start", end.millis())
    )

    collection_size = lst_window.size()

    # NULL-SAFE FIX (identical pattern to Part 5): fall back to a fully
    # masked dummy image if no composite exists in the window, so the
    # pipeline reports 100% missing instead of crashing.
    composite = ee.Image(ee.Algorithms.If(
        collection_size.gt(0),
        lst_window.sort("system:time_start", False).first(),
        ee.Image.constant(0).rename("LST_Day_1km")
            .addBands(ee.Image.constant(0).rename("QC_Day"))
            .addBands(ee.Image.constant(0).rename("LST_Night_1km"))
            .addBands(ee.Image.constant(0).rename("QC_Night"))
            .selfMask()
    ))

    lst_day_raw = composite.select("LST_Day_1km")
    lst_night_raw = composite.select("LST_Night_1km")
    qc_day_raw = composite.select("QC_Day")
    qc_night_raw = composite.select("QC_Night")

    day_valid = qc_mask(qc_day_raw).And(cropland_mask)
    night_valid = qc_mask(qc_night_raw).And(cropland_mask)

    # Scale: 0.02 * DN - 273.15 (Kelvin DN -> Celsius), per playbook 3.2
    lst_day_c = lst_day_raw.multiply(0.02).subtract(273.15).updateMask(day_valid).rename("lst_day_c")
    lst_night_c = lst_night_raw.multiply(0.02).subtract(273.15).updateMask(night_valid).rename("lst_night_c")

    total_cropland_count = cropland_mask.selfMask().rename("total_cropland")
    valid_day_count = day_valid.selfMask().rename("valid_day")

    lst_reduced = ee.Image.cat([lst_day_c, lst_night_c]).reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=1000,
        tileScale=4
    )

    count_reduced = ee.Image.cat([total_cropland_count, valid_day_count]).reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.count(),
        scale=1000,
        tileScale=4
    )

    def merge_feature(f):
        tid = f.get("taluka_id")
        match = count_reduced.filter(ee.Filter.eq("taluka_id", tid)).first()
        total_px = ee.Number(match.get("total_cropland"))
        valid_px = ee.Number(match.get("valid_day"))
        missing_pct = ee.Number(1).subtract(valid_px.divide(total_px)).multiply(100)
        return f.set({
            "lst_missing_pct": missing_pct,
            "year": year, "month": month, "dekad": dekad
        })

    return lst_reduced.map(merge_feature)

# ---------------------------------------------------------
# 5. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad_lst(year, month, dekad))

    merged = all_dekads[0]
    for fc in all_dekads[1:]:
        merged = merged.merge(fc)
    return merged

# ---------------------------------------------------------
# 6. Dispatch yearly export tasks
# ---------------------------------------------------------
# TEST FIRST with a single year before running the full range:
START_YEAR = 2002
END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_lst_v1_{year}",
        folder="kairos_modis_lst",
        fileNamePrefix=f"modis_lst_v1_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress with scripts/29_check_lst_tasks.py")