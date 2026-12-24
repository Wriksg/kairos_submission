# scripts/check_pillar4_real_keys.py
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
qa_mask = ee.Image(composite).select("SummaryQA").lte(1)
ndvi_scaled = (
    ee.Image(composite)
    .select("NDVI")
    .multiply(0.0001)
    .updateMask(qa_mask.And(cropland_mask))
    .rename("ndvi_cropland")
)

reduced = ndvi_scaled.reduceRegions(
    collection=talukas.filter(ee.Filter.eq("taluka_id", "MH_LAT_02")),
    reducer=GEOSTATS_REDUCER,
    scale=250,
    tileScale=4,
)

info = reduced.getInfo()
props = info["features"][0]["properties"]
print("FULL RAW PROPERTIES DICT:")
for k, v in props.items():
    print(f"  {k!r}: {v}")