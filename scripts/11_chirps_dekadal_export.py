"""
PROJECT KAIROS - Part 3: CHIRPS Dekadal Rainfall Extraction (1981-2024)
Script: 11_chirps_dekadal_export.py

Dispatches 44 yearly ee.batch.Export.table.toDrive tasks (one per year),
each containing 36 dekads x 76 Talukas = 2,736 rows per year.
Variables: rain_mm, dry_days, max_dry_spell_days

Output goes to Google Drive folder: kairos_chirps_dekadal/
You must then download the 44 CSVs manually (or via Drive API) before
merging them in a later script.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries (same local-fallback pattern as Part 2)
# ---------------------------------------------------------
GEOJSON_PATH = "../data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Dekad date-range helper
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
# 3. Per-dekad CHIRPS feature extraction
# ---------------------------------------------------------
CHIRPS = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
DRY_THRESHOLD = 2.5  # mm, IMD rainy-day threshold

def extract_dekad(year, month, dekad):
    start, end = get_dekad_range(year, month, dekad)
    chirps_window = CHIRPS.filterDate(start, end)

    rain_sum = chirps_window.sum().rename("rain_mm")
    dry_day_imgs = chirps_window.map(lambda img: img.lt(DRY_THRESHOLD).rename("is_dry"))
    dry_days = dry_day_imgs.sum().rename("dry_days")

    # max_dry_spell_days: longest consecutive run of dry days within the dekad.
    # Computed via a cumulative-reset trick: for each day, if dry, carry forward
    # (prev_run + 1), else reset to 0; take max across the dekad window.
    dry_list = dry_day_imgs.toList(dry_day_imgs.size())
    n = dry_list.size()

    def spell_fold(i, acc):
        acc = ee.Image(acc)
        running = acc.select("running")
        max_run = acc.select("max_run")
        day_img = ee.Image(dry_list.get(i)).select("is_dry")
        new_running = running.add(1).multiply(day_img)  # reset to 0 if not dry
        new_max = max_run.max(new_running)
        return new_running.rename("running").addBands(new_max.rename("max_run"))

    init = ee.Image.cat([
        ee.Image(0).rename("running"),
        ee.Image(0).rename("max_run")
    ]).toFloat()

    spell_result = ee.Image(
        ee.List.sequence(0, n.subtract(1)).iterate(spell_fold, init)
    )
    max_dry_spell = spell_result.select("max_run").rename("max_dry_spell_days")

    stack = ee.Image.cat([rain_sum, dry_days, max_dry_spell])

    reduced = stack.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=1000,
        tileScale=4
    )

    return reduced.map(lambda f: f.set({
        "year": year, "month": month, "dekad": dekad
    }))

# ---------------------------------------------------------
# 4. Build one year's full 36-dekad FeatureCollection
# ---------------------------------------------------------
def build_year_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad(year, month, dekad))

    merged = all_dekads[0]
    for fc in all_dekads[1:]:
        merged = merged.merge(fc)
    return merged

# ---------------------------------------------------------
# 5. Dispatch 44 yearly export tasks (1981-2024)
# ---------------------------------------------------------
START_YEAR = 1981
END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_chirps_{year}",
        folder="kairos_chirps_dekadal",
        fileNamePrefix=f"chirps_dekadal_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Monitor progress at: https://code.earthengine.google.com/tasks")
print("Or run 12_check_chirps_tasks.py to poll status from Python.")