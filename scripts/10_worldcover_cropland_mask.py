import ee
import geopandas as gpd
import json
import pandas as pd
import time

ee.Initialize(project='arnab1-515615')

GEOJSON_PATH = "../data/processed/marathwada_talukas_full.geojson"

gdf = gpd.read_file(GEOJSON_PATH)
print(f"Loaded {len(gdf)} Talukas from local file.")

geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print("Feature count:", talukas.size().getInfo())
# ---------------------------------------------------------
# 3. Build the cropland mask (ESA WorldCover v200, 2021)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)  # Class 40 = Cropland

cropland_area_img = cropland_mask.selfMask().multiply(ee.Image.pixelArea())

# ---------------------------------------------------------
# 4. Zonal sum per Taluka at native 10m resolution
# ---------------------------------------------------------
stats = cropland_area_img.reduceRegions(
    collection=talukas,
    reducer=ee.Reducer.sum().setOutputs(["cropland_area_m2"]),
    scale=10,
    tileScale=8
)

# ---------------------------------------------------------
# 5. Pull results client-side
# ---------------------------------------------------------
print("Running reduceRegions (this can take 1-3 minutes at 10m)...")
start_time = time.time()
result = stats.getInfo()
print(f"Done in {time.time() - start_time:.1f}s")

records = []
for feat in result["features"]:
    props = feat["properties"]
    cropland_area_m2 = props.get("cropland_area_m2", 0) or 0
    cropland_km2 = cropland_area_m2 / 1e6

    taluka_id = props.get("taluka_id")
    taluka_name = props.get("taluka_name")
    district_name = props.get("district_name")
    area_km2 = props.get("area_km2")

    cropland_pct = (100 * cropland_km2 / area_km2) if area_km2 else None

    records.append({
        "taluka_id": taluka_id,
        "taluka_name": taluka_name,
        "district_name": district_name,
        "area_km2": area_km2,
        "cropland_km2": round(cropland_km2, 3),
        "cropland_pct": round(cropland_pct, 2) if cropland_pct is not None else None
    })

df = pd.DataFrame(records)

# ---------------------------------------------------------
# 6. Sanity checks
# ---------------------------------------------------------
assert len(df) == 76, f"Expected 76 Talukas, got {len(df)}"
assert df["cropland_pct"].max() <= 100, "cropland_pct exceeds 100 somewhere — check area units"
assert df["cropland_pct"].min() >= 0, "Negative cropland_pct found — check mask logic"

n_outliers = df[(df["cropland_pct"] < 10) | (df["cropland_pct"] > 95)].shape[0]
if n_outliers > 0:
    print(f"WARNING: {n_outliers} Taluka(s) have cropland_pct outside typical 10-95% range. Review:")
    print(df[(df["cropland_pct"] < 10) | (df["cropland_pct"] > 95)])

# ---------------------------------------------------------
# 7. Save output
# ---------------------------------------------------------
import os
os.makedirs("../data/raw", exist_ok=True)
out_path = "../data/raw/cropland_stats.csv"
df.to_csv(out_path, index=False)

print(f"\nSaved {len(df)} rows to {out_path}")
print(df[["taluka_id", "taluka_name", "cropland_km2", "cropland_pct"]].describe(include="all"))