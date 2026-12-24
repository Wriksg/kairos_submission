# scripts/check_pillar4_null_source.py
import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)

worldcover = ee.ImageCollection("ESA/WorldCover/v200").first()
cropland_mask = worldcover.select("Map").eq(40)

GEOSTATS_REDUCER = (
    ee.Reducer.mean()
    .combine(ee.Reducer.stdDev(), "", True)
    .combine(ee.Reducer.percentile([10, 50, 90]), "", True)
)

# Pick one known dekad from the 2023 test (Jan, dekad 1)
start = ee.Date.fromYMD(2023, 1, 1)
end = ee.Date.fromYMD(2023, 1, 10).advance(1, "day")
search_start = start.advance(-8, "day")
search_end = end.advance(8, "day")

modis = (
    ee.ImageCollection("MODIS/061/MOD13Q1")
    .filterDate(search_start, search_end)
    .filter(ee.Filter.lte("system:time_start", end.millis()))
)
composite = modis.sort("system:time_start", False).first()
ndvi_scaled = (
    ee.Image(composite)
    .select("NDVI")
    .multiply(0.0001)
    .updateMask(cropland_mask)
    .rename("ndvi_cropland")
)

reduced = ndvi_scaled.reduceRegions(
    collection=talukas,
    reducer=GEOSTATS_REDUCER,
    scale=250,
    tileScale=4,
)

# Dump raw properties for every feature — no pow, no null-guard, just the facts
info = reduced.getInfo()
for feat in info["features"]:
    props = feat["properties"]
    print(props.get("taluka_id"), "| mean:", props.get("ndvi_cropland_mean"),
          "| stdDev:", props.get("ndvi_cropland_stdDev"),
          "| p10:", props.get("ndvi_cropland_p10"),
          "| p90:", props.get("ndvi_cropland_p90"),
          "| keys present:", list(props.keys()))
    print("Raw plain-key mean for MH_LAT_02:", 
      [f["properties"].get("ndvi_cropland_mean") for f in info["features"] if f["properties"].get("taluka_id") == "MH_LAT_02"])