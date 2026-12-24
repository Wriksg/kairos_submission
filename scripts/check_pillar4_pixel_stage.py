# scripts/check_pillar4_pixel_stage.py
import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)

lat02 = talukas.filter(ee.Filter.eq("taluka_id", "MH_LAT_02")).first()
lat02_geom = lat02.geometry()

worldcover = ee.ImageCollection("ESA/WorldCover/v200").first()
cropland_mask = worldcover.select("Map").eq(40)

start = ee.Date.fromYMD(2023, 1, 1)
end = ee.Date.fromYMD(2023, 1, 10).advance(1, "day")
search_start = start.advance(-8, "day")
search_end = end.advance(8, "day")

modis_coll = (
    ee.ImageCollection("MODIS/061/MOD13Q1")
    .filterDate(search_start, search_end)
    .filter(ee.Filter.lte("system:time_start", end.millis()))
)

print("MODIS images found in window:", modis_coll.size().getInfo())

composite = modis_coll.sort("system:time_start", False).first()
print("Composite band names:", ee.Image(composite).bandNames().getInfo())

# Stage 1: raw NDVI, no mask, count valid pixels over MH_LAT_02
ndvi_raw = ee.Image(composite).select("NDVI").multiply(0.0001)
count_raw = ndvi_raw.reduceRegion(
    reducer=ee.Reducer.count(), geometry=lat02_geom, scale=250, tileScale=4, maxPixels=1e9
).getInfo()
print("Stage 1 (raw NDVI, no mask) valid pixel count:", count_raw)

# Stage 2: cropland mask alone, count pixels where mask == 1
count_mask = cropland_mask.reduceRegion(
    reducer=ee.Reducer.sum(), geometry=lat02_geom, scale=250, tileScale=4, maxPixels=1e9
).getInfo()
print("Stage 2 (cropland mask sum, i.e. # cropland pixels) over MH_LAT_02:", count_mask)

# Stage 3: NDVI with QA mask only (no cropland mask)
qa_mask = ee.Image(composite).select("SummaryQA").lte(1)
ndvi_qa_only = ndvi_raw.updateMask(qa_mask)
count_qa = ndvi_qa_only.reduceRegion(
    reducer=ee.Reducer.count(), geometry=lat02_geom, scale=250, tileScale=4, maxPixels=1e9
).getInfo()
print("Stage 3 (NDVI + QA mask only) valid pixel count:", count_qa)

# Stage 4: full pipeline (QA + cropland mask) -- what script 40 actually does
ndvi_full = ndvi_raw.updateMask(qa_mask.And(cropland_mask))
count_full = ndvi_full.reduceRegion(
    reducer=ee.Reducer.count(), geometry=lat02_geom, scale=250, tileScale=4, maxPixels=1e9
).getInfo()
print("Stage 4 (QA + cropland mask, full pipeline) valid pixel count:", count_full)
