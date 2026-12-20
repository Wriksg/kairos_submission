"""
PROJECT KAIROS - Part 7a: WorldPop Rural Population Exposure
Script: 20_worldpop_population.py

Computes static population_total per Taluka using WorldPop/GP/100m/pop
(2020 India unconstrained), via zonal sum at native 100m resolution.

Then assembles the official taluka_static_metadata.csv combining:
taluka_id, taluka_name, district_name, area_km2, cropland_km2, cropland_pct,
population_total, centroid_lat, centroid_lon

This is the file Role 3 (MILP/OR-Tools engineer) is directly waiting on.
"""

import ee
import geopandas as gpd
import json
import pandas as pd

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
# 2. WorldPop 2020 India unconstrained, 100m
# ---------------------------------------------------------
worldpop = ee.ImageCollection("WorldPop/GP/100m/pop") \
    .filter(ee.Filter.eq("country", "IND")) \
    .filter(ee.Filter.eq("year", 2020)) \
    .mosaic()

# ---------------------------------------------------------
# 3. Zonal sum per Taluka
# ---------------------------------------------------------
stats = worldpop.reduceRegions(
    collection=talukas,
    reducer=ee.Reducer.sum().setOutputs(["population_total"]),
    scale=100,
    tileScale=8
)

print("Running reduceRegions (may take 1-3 minutes at 100m)...")
result = stats.getInfo()

records = []
for feat in result["features"]:
    props = feat["properties"]
    records.append({
        "taluka_id": props.get("taluka_id"),
        "taluka_name": props.get("taluka_name"),
        "district_name": props.get("district_name"),
        "area_km2": props.get("area_km2"),
        "centroid_lat": props.get("centroid_lat"),
        "centroid_lon": props.get("centroid_lon"),
        "population_total": round(props.get("population_total", 0) or 0)
    })

df = pd.DataFrame(records)

# ---------------------------------------------------------
# 4. Sanity checks
# ---------------------------------------------------------
assert len(df) == 76, f"Expected 76 Talukas, got {len(df)}"
assert (df["population_total"] >= 0).all(), "Negative population found — check data"

print(f"\nPopulation stats:")
print(df["population_total"].describe())

n_zero = (df["population_total"] == 0).sum()
if n_zero > 0:
    print(f"WARNING: {n_zero} Talukas show population_total = 0 — check for issues.")
else:
    print("All 76 Talukas have non-zero population. PASSED.")

# ---------------------------------------------------------
# 5. Merge with cropland_stats.csv to build taluka_static_metadata.csv
# ---------------------------------------------------------
cropland = pd.read_csv("../data/raw/cropland_stats.csv")

metadata = df.merge(
    cropland[["taluka_id", "cropland_km2", "cropland_pct"]],
    on="taluka_id",
    how="left"
)

# Reorder columns to match playbook Part 8.2 schema exactly
metadata = metadata[[
    "taluka_id", "taluka_name", "district_name", "area_km2",
    "cropland_km2", "cropland_pct", "population_total",
    "centroid_lat", "centroid_lon"
]]

# Check the merge didn't introduce any NaNs
nan_check = metadata.isna().sum()
if nan_check.sum() > 0:
    print(f"\nWARNING: NaNs found after merging with cropland_stats:")
    print(nan_check[nan_check > 0])
else:
    print("\nMerge with cropland_stats.csv clean, no NaNs.")

# ---------------------------------------------------------
# 6. Save outputs
# ---------------------------------------------------------
import os
os.makedirs("../data/processed", exist_ok=True)

df.to_csv("../data/raw/worldpop_population.csv", index=False)
metadata.to_csv("../data/processed/taluka_static_metadata.csv", index=False)

print(f"\nSaved: data/raw/worldpop_population.csv ({len(df)} rows)")
print(f"Saved: data/processed/taluka_static_metadata.csv ({len(metadata)} rows)")
print("\nFinal metadata preview:")
print(metadata.head())