"""
Script 36: GRACE-FO Mascon export (Pillar 3B)
Reads:  data/processed/marathwada_talukas_full.geojson   (READ-ONLY)
Exports district-level mean lwe_thickness (Liquid Water Equivalent Thickness)
from NASA GRACE/GRACE-FO Mascon CRI product, 2002-2024.

IMPORTANT (scientific honesty rules from playbook):
- GRACE native resolution is ~300km. We aggregate to DISTRICT level only
  (8 districts), never pretend taluka-level resolution.
- The 2017-2018 GRACE-to-GRACE-FO mission gap is left as-is in the export;
  downstream (script 38) must NOT interpolate across it.

Never modifies any existing geojson.
"""

import os
import json
import time
import geopandas as gpd
import ee

ee.Initialize(project='arnab1-515615')

# ------------------------------------------------------------------
# Paths (mirrors script 27's convention)
# ------------------------------------------------------------------
PROCESSED_DIR = os.path.join("data", "processed")
BOUNDARY_PATH = os.path.join(PROCESSED_DIR, "marathwada_talukas_full.geojson")

# ------------------------------------------------------------------
# 1. Load taluka boundaries (read-only) and dissolve to district level
# ------------------------------------------------------------------
print(f"Loading boundaries from {BOUNDARY_PATH} ...")
talukas = gpd.read_file(BOUNDARY_PATH)

assert "taluka_id" in talukas.columns, "taluka_id column missing in geojson"
assert "district_name" in talukas.columns, "district_name column missing in geojson"
assert talukas["taluka_id"].nunique() == 76, (
    f"Expected 76 talukas, found {talukas['taluka_id'].nunique()}"
)
print(f"Loaded {len(talukas)} taluka polygons.")

talukas_wgs84 = talukas.to_crs(epsg=4326)

print("Dissolving talukas into districts ...")
districts_gdf = talukas_wgs84.dissolve(by="district_name", as_index=False)
districts_gdf = districts_gdf[["district_name", "geometry"]]

n_districts = districts_gdf["district_name"].nunique()
print(f"Dissolved into {n_districts} districts: "
      f"{sorted(districts_gdf['district_name'].tolist())}")

assert n_districts == 8, f"Expected 8 districts, got {n_districts}"

# ------------------------------------------------------------------
# 2. Build EE FeatureCollection from district geometries
# ------------------------------------------------------------------
def district_to_ee_feature(row):
    geom_json = json.loads(
        gpd.GeoSeries([row.geometry]).to_json()
    )["features"][0]["geometry"]
    return ee.Feature(ee.Geometry(geom_json), {"district_name": row["district_name"]})

print("Building EE FeatureCollection from district geometries ...")
ee_features = [district_to_ee_feature(row) for _, row in districts_gdf.iterrows()]
districts = ee.FeatureCollection(ee_features)

print(f"EE district FeatureCollection size check: {districts.size().getInfo()}")

# ------------------------------------------------------------------
# 3. Load GRACE-FO Mascon collection
# ------------------------------------------------------------------
grace = (
    ee.ImageCollection('NASA/GRACE/MASS_GRIDS_V04/MASCON_CRI')
    .select('lwe_thickness')
    .filterDate('2002-01-01', '2024-12-31')
)

print(f"Total GRACE images in range: {grace.size().getInfo()}")

# ------------------------------------------------------------------
# 4. Reduce per-image to district means, batched by year
# ------------------------------------------------------------------
YEARS = list(range(2002, 2025))


def reduce_image_to_districts(image):
    date = ee.Date(image.get('system:time_start'))
    reduced = image.reduceRegions(
        collection=districts,
        reducer=ee.Reducer.mean(),
        scale=10000,
    )

    def tag(feature):
        return feature.set({
            'date': date.format('YYYY-MM-dd'),
            'year': date.get('year'),
            'month': date.get('month'),
            'native_res_km': 300,
        })

    return reduced.map(tag)


tasks = []

for year in YEARS:
    year_start = f'{year}-01-01'
    year_end = f'{year}-12-31'

    year_images = grace.filterDate(year_start, year_end)
    count = year_images.size().getInfo()

    if count == 0:
        print(f"[{year}] 0 images (expected during mission gap, or year "
              f"outside mission coverage) — skipping export, no task created")
        continue

    year_table = year_images.map(reduce_image_to_districts).flatten()

    task = ee.batch.Export.table.toDrive(
        collection=ee.FeatureCollection(year_table),
        description=f'grace_fo_district_{year}',
        folder='kairos_geo_omega_grace',
        fileNamePrefix=f'grace_fo_district_{year}',
        fileFormat='CSV',
        selectors=[
            'district_name', 'date', 'year', 'month',
            'mean', 'native_res_km'
        ],
    )
    task.start()
    tasks.append((year, task))
    print(f"[{year}] dispatched: {count} images -> task "
          f"'grace_fo_district_{year}' (id: {task.id})")

    time.sleep(1)

print(f"\nDispatched {len(tasks)} export tasks.")
print("Run scripts/37_check_grace_tasks.py to monitor completion.")