"""
Script 43: Part 8 - 10m Visual Overlay raster export
Exports actual pixel-level imagery (not table stats) for the 5 showcase
talukas, for the two confirmed showcase windows:
  - Aug 2017, dekad 1  (cloud-blinded MODIS, valid SAR — proves cloud penetration)
  - Oct 2018, all 3 dekads (dry-down contrast)

Layers exported per window:
  1. MODIS NDVI (cloud-masked, shows gray/missing holes)       -> 250m
  2. Sentinel-1 WCM-style RVI/backscatter composite (10m)       -> 10m
  3. MODIS LST day (thermal stress)                             -> 1km

Output: GeoTIFFs to Drive folder 'kairos_part8_overlays', one per
taluka per window per layer. Rendered into side-by-side PNGs locally
in script 44 (after download).

FIX (this version): VV/VH from COPERNICUS/S1_GRD are stored in dB
(log scale, typically -25 to 0). The RVI formula 4*VH/(VV+VH) is only
physically valid on linear power values. Previously vv/vh were used
directly in dB form, causing vv+vh to approach zero or flip sign,
producing non-physical RVI values (observed: -428 to 236 instead of
the expected 0-2 range, affecting ~99% of pixels). Fix: convert dB to
linear power (sigma0_lin = 10^(sigma0_dB/10)) before computing RVI,
matching the conversion already specified in Part 2 of the playbook.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load only the 5 showcase talukas (small AOI = light compute)
# ---------------------------------------------------------
SHOWCASE_TALUKAS = ['MH_BID_02', 'MH_DHA_02', 'MH_DHA_05', 'MH_LAT_02', 'MH_LAT_06']

GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
gdf_subset = gdf[gdf['taluka_id'].isin(SHOWCASE_TALUKAS)]
assert len(gdf_subset) == 5, f"Expected 5 showcase talukas, found {len(gdf_subset)}"

geojson_dict = json.loads(gdf_subset.to_json())
showcase_fc = ee.FeatureCollection(geojson_dict)
print(f"Loaded {showcase_fc.size().getInfo()} showcase talukas.")

cropland_mask = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").eq(40)

# ---------------------------------------------------------
# 2. Define the two showcase windows (confirmed from script 42's scan)
# ---------------------------------------------------------
WINDOWS = [
    {"label": "2017_08_dekad1_cloudblind", "start": "2017-08-01", "end": "2017-08-11"},
    {"label": "2018_10_dekad1", "start": "2018-10-01", "end": "2018-10-11"},
    {"label": "2018_10_dekad2", "start": "2018-10-11", "end": "2018-10-21"},
    {"label": "2018_10_dekad3", "start": "2018-10-21", "end": "2018-10-31"},
]

tasks = []

for window in WINDOWS:
    label = window["label"]
    start = ee.Date(window["start"])
    end = ee.Date(window["end"])

    # --- Layer 1: MODIS NDVI, cloud-masked (shows gray holes where clouded) ---
    modis = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(start.advance(-8, "day"), end.advance(8, "day"))
        .filter(ee.Filter.lte("system:time_start", end.millis()))
        .sort("system:time_start", False)
        .first()
    )
    qa_mask = ee.Image(modis).select("SummaryQA").lte(1)
    ndvi_img = (
        ee.Image(modis).select("NDVI").multiply(0.0001)
        .updateMask(qa_mask.And(cropland_mask))
        .rename("ndvi_cropland")
        .clip(showcase_fc)
    )

    # --- Layer 2: Sentinel-1 VV/VH composite (10m, cloud-immune) ---
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    vv_db = s1.select("VV").mean()
    vh_db = s1.select("VH").mean()

    # Convert dB -> linear power before computing the ratio.
    # sigma0_lin = 10^(sigma0_dB / 10)
    vv_lin = ee.Image(10).pow(vv_db.divide(10))
    vh_lin = ee.Image(10).pow(vh_db.divide(10))

    rvi_img = (
        vh_lin.multiply(4).divide(vv_lin.add(vh_lin))
        .updateMask(cropland_mask)
        .rename("sar_rvi_cropland")
        .clip(showcase_fc)
    )

    # --- Layer 3: MODIS LST day (thermal stress, 1km) ---
    lst_source = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterDate(start.advance(-8, "day"), end.advance(8, "day"))
        .filter(ee.Filter.lte("system:time_start", end.millis()))
        .sort("system:time_start", False)
        .first()
    )
    lst_qc = ee.Image(lst_source).select("QC_Day").bitwiseAnd(3).lte(1)
    lst_day_c = (
        ee.Image(lst_source).select("LST_Day_1km").multiply(0.02).subtract(273.15)
        .updateMask(lst_qc.And(cropland_mask))
        .rename("lst_day_c")
        .clip(showcase_fc)
    )

    # --- Dispatch one multi-band export per window (all 3 layers stacked) ---
    stacked = ee.Image.cat([ndvi_img, rvi_img, lst_day_c])

    task = ee.batch.Export.image.toDrive(
        image=stacked,
        description=f"part8_overlay_{label}",
        folder="kairos_part8_overlays",
        fileNamePrefix=f"part8_overlay_{label}",
        region=showcase_fc.geometry(),  # actual taluka shapes, not bounding box
        scale=10,
        maxPixels=1e9,
        fileFormat="GeoTIFF",
    )
    task.start()
    tasks.append((label, task))
    print(f"Dispatched: {label} -> task {task.id}")

print(f"\nAll {len(tasks)} overlay export tasks dispatched.")
print("Run scripts/44_check_overlay_tasks.py to monitor (write next, mirrors 37/41).")