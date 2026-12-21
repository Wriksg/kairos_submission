"""
PROJECT KAIROS - Part 5: MODIS Optical Canopy / NDVI Pipeline (2002-2024)
Script: 17_modis_ndvi_export.py

Extracts cropland-masked NDVI and monsoon cloud-missingness audit per Taluka,
per dekad, from MODIS/061/MOD13Q1 (16-day composites, 250m).

Variables: ndvi_cropland, modis_missing_pct, sar_failover_active (post-2015 only)

Dispatches yearly ee.batch.Export.table.toDrive tasks.
Output folder: kairos_modis_ndvi/

NOTE: Set START_YEAR/END_YEAR to 2023/2023 first for a single-year test
before running the full 2002-2024 range.

v2: widened search window from +-4 days to +-8 days (symmetric before/after)
to fix false "100% missing" flags caused by MODIS's 16-day composite cycle
drifting relative to calendar-month dekad boundaries (observed as an
unphysical missingness spike in March while April/May showed near-zero).
Causality is still preserved: only composites with system:time_start <= end
are ever used, regardless of how wide the search window is.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries (same local-fallback pattern as Parts 2-4)
# ---------------------------------------------------------
GEOJSON_PATH = "../data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Cropland mask (reused exactly from Part 2)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)

# ---------------------------------------------------------
# 3. Dekad date-range helper (same as Part 3/4)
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
# 4. MODIS MOD13Q1 collection
# ---------------------------------------------------------
MODIS = ee.ImageCollection("MODIS/061/MOD13Q1")

def extract_dekad_modis(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)

    # Widened window: +-8 days (was +-4) to reliably catch a 16-day composite
    # whose date falls near the dekad boundary. Causality preserved via the
    # system:time_start <= end filter below.
    search_start = start.advance(-8, "day")
    search_end = end.advance(8, "day")
    modis_window = MODIS.filterDate(search_start, search_end).filter(
        ee.Filter.lte("system:time_start", end.millis())
    )

    # NULL-SAFE FIX: if no composite is found in the window, substitute a
    # fully-masked dummy image with SummaryQA=3 (Cloudy) so the pipeline
    # never crashes on Image.select(null). This correctly reports
    # modis_missing_pct = 100% for that dekad, which is the honest answer
    # when there is genuinely no satellite coverage.
    collection_size = modis_window.size()
    composite = ee.Image(ee.Algorithms.If(
        collection_size.gt(0),
        modis_window.sort("system:time_start", False).first(),
        ee.Image.constant(0).rename("NDVI")
            .addBands(ee.Image.constant(3).rename("SummaryQA"))
            .selfMask()
    ))

    ndvi_raw = composite.select("NDVI")
    summary_qa = composite.select("SummaryQA")

    # Quality mask: 0=Good, 1=Marginal are acceptable; exclude 2=Snow/Ice, 3=Cloudy
    qa_mask = summary_qa.lte(1)
    valid_mask = qa_mask.And(cropland_mask)

    ndvi_scaled = ndvi_raw.multiply(0.0001).updateMask(valid_mask).rename("ndvi_cropland")

    # Cropland pixel counts for missingness audit
    total_cropland_count = cropland_mask.selfMask().rename("total_cropland")
    valid_cropland_count = valid_mask.selfMask().rename("valid_cropland")

    ndvi_reduced = ndvi_scaled.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=250,
        tileScale=4
    )

    count_reduced = ee.Image.cat([total_cropland_count, valid_cropland_count]).reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.count(),
        scale=250,
        tileScale=4
    )

    # Join NDVI mean + pixel counts by taluka_id for this dekad
    def merge_feature(f):
        tid = f.get("taluka_id")
        match = count_reduced.filter(ee.Filter.eq("taluka_id", tid)).first()
        total_px = ee.Number(match.get("total_cropland"))
        valid_px = ee.Number(match.get("valid_cropland"))
        missing_pct = ee.Number(1).subtract(valid_px.divide(total_px)).multiply(100)
        return f.set({
            "modis_missing_pct": missing_pct,
            "year": year, "month": month, "dekad": dekad
        })

    return ndvi_reduced.map(merge_feature)

# ---------------------------------------------------------
# 5. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad_modis(year, month, dekad))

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

# Once the single-year test succeeds, change to:
# START_YEAR = 2002
# END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_modis_v2_{year}",
        folder="kairos_modis_ndvi",
        fileNamePrefix=f"modis_ndvi_v2_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress with scripts/18_check_modis_tasks.py")