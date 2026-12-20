"""
PROJECT KAIROS - Part 6b: 10-Meter Village Stress Overlays
Script: 25_sar_village_overlays.py

Exports 10m cropland-masked Sentinel-1 RVI rasters as color-mapped
transparent PNGs + bounding-box JSON for 5 high-impact drought Talukas,
at 3 key crisis dekads, per playbook Section 7.2 ("the demo showstopper").

Output: data/processed/sar_10m/{taluka_id}_{date}.png and .json

v2: added scene-count check with fallback widening (+-8 days, then +-16
days) and graceful skip when truly zero Sentinel-1 coverage exists for a
given Taluka/dekad (this happened for Latur @ Aug 2015 dekad 2 in testing -
likely a genuine historical coverage gap shortly after Sentinel-1A's 2014
launch, before India tasking became comprehensive). Previously this
silently produced blank, all-transparent PNGs with no warning.
"""

import ee
import geopandas as gpd
import json
import os
import requests
import pandas as pd

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries, filter to the 5 target Talukas
# ---------------------------------------------------------
GEOJSON_PATH = "../data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)

TARGET_TALUKAS = ["Latur", "Ausa", "Ashti", "Dharashiv", "Paranda"]
target_gdf = gdf[gdf["taluka_name"].isin(TARGET_TALUKAS)]

print(f"Found {len(target_gdf)} of {len(TARGET_TALUKAS)} target Talukas:")
print(target_gdf[["taluka_id", "taluka_name", "district_name"]].to_string(index=False))

if len(target_gdf) != len(TARGET_TALUKAS):
    found_names = set(target_gdf["taluka_name"])
    missing = set(TARGET_TALUKAS) - found_names
    print(f"\nWARNING: Could not find: {missing}. Check exact spelling in geojson.")

# ---------------------------------------------------------
# 2. Cropland mask (reused from Part 2)
# ---------------------------------------------------------
worldcover = ee.Image("ESA/WorldCover/v200/2021").select("Map")
cropland_mask = worldcover.eq(40)

# ---------------------------------------------------------
# 3. Crisis dekads to export (playbook Section 7.2)
# ---------------------------------------------------------
CRISIS_DEKADS = [
    # NOTE: Original playbook spec was 2015-08-d2, but diagnostic confirmed
    # ZERO Sentinel-1 scenes exist over Marathwada for all of 2015 and most
    # of 2016 (only 2015-03-03 and 2016-02-26 exist as isolated scenes;
    # regular systematic coverage only begins 2016-09-29). Substituted with
    # 2016-10-d2 (covers the Oct 11/23 2016 scenes) as the earliest point
    # with genuine, reliable SAR data during the broader 2015-16 drought
    # crisis period, since the original date is structurally unobtainable.
    {"label": "2016-10-d2", "year": 2016, "month": 10, "dekad": 2},
    {"label": "2018-10-d2", "year": 2018, "month": 10, "dekad": 2},
    {"label": "2023-07-d2", "year": 2023, "month": 7, "dekad": 2},
]

def get_dekad_range(year, month, dekad):
    start_day = 1 if dekad == 1 else (11 if dekad == 2 else 21)
    start = ee.Date.fromYMD(year, month, start_day)
    if dekad < 3:
        end = start.advance(10, "day")
    else:
        end = ee.Date.fromYMD(year, month, 1).advance(1, "month")
    return start, end

S1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
    .filter(ee.Filter.eq("instrumentMode", "IW")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")) \
    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))

def compute_rvi_image(year, month, dekad, geom):
    start, end = get_dekad_range(year, month, dekad)
    search_start = start.advance(-8, "day")
    search_end = end.advance(8, "day")
    s1_window = S1.filterBounds(geom).filterDate(search_start, search_end).filter(
        ee.Filter.lte("system:time_start", end.millis())
    )

    scene_count = s1_window.size().getInfo()

    if scene_count == 0:
        # Fallback: widen to +-16 days before giving up entirely.
        # Historical Sentinel-1 coverage over India was sparser in
        # 2014-2016, shortly after launch, so early crisis dekads
        # (e.g. Aug 2015) may need a wider net.
        search_start2 = start.advance(-16, "day")
        search_end2 = end.advance(16, "day")
        s1_window = S1.filterBounds(geom).filterDate(search_start2, search_end2).filter(
            ee.Filter.lte("system:time_start", end.millis())
        )
        scene_count = s1_window.size().getInfo()
        print(f"    (0 scenes in +-8 days, widened to +-16 days: found {scene_count})")

    if scene_count == 0:
        return None, 0

    vv_lin = s1_window.select("VV").map(lambda img: ee.Image(10).pow(img.divide(10))).mean()
    vh_lin = s1_window.select("VH").map(lambda img: ee.Image(10).pow(img.divide(10))).mean()
    rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin)).rename("sar_rvi")
    return rvi.updateMask(cropland_mask).clamp(0, 1), scene_count

# ---------------------------------------------------------
# 4. Color palette for RVI visualization (low=brown/stressed, high=green/healthy)
# ---------------------------------------------------------
RVI_VIS_PARAMS = {
    "min": 0.3,
    "max": 0.8,
    "palette": ["8B4513", "D2B48C", "F0E68C", "9ACD32", "228B22"]
}

# ---------------------------------------------------------
# 5. Export loop: for each Taluka x each crisis dekad
# ---------------------------------------------------------
OUT_DIR = "../data/processed/sar_10m"
os.makedirs(OUT_DIR, exist_ok=True)

manifest = []

for _, taluka_row in target_gdf.iterrows():
    taluka_id = taluka_row["taluka_id"]
    taluka_name = taluka_row["taluka_name"]
    geom = taluka_row["geometry"]
    bounds = geom.bounds  # (minx, miny, maxx, maxy)

    ee_geom = ee.Geometry.Rectangle(list(bounds))

    for crisis in CRISIS_DEKADS:
        label = crisis["label"]
        print(f"\nProcessing {taluka_name} ({taluka_id}) @ {label}...")

        rvi_img, scene_count = compute_rvi_image(
            crisis["year"], crisis["month"], crisis["dekad"], ee_geom
        )

        if rvi_img is None:
            print(f"  SKIPPED: 0 Sentinel-1 scenes found even after widening to +-16 days.")
            manifest.append({
                "taluka_id": taluka_id, "taluka_name": taluka_name,
                "label": label, "status": "no_data", "scene_count": 0
            })
            continue

        rvi_clipped = rvi_img.clip(ee_geom)
        vis_img = rvi_clipped.visualize(**RVI_VIS_PARAMS)

        try:
            url = vis_img.getThumbURL({
                "region": ee_geom,
                "dimensions": 1024,
                "format": "png",
                "crs": "EPSG:4326"
            })

            png_resp = requests.get(url, timeout=60)
            png_resp.raise_for_status()

            filename = f"{taluka_id}_{label}"
            png_path = os.path.join(OUT_DIR, f"{filename}.png")
            with open(png_path, "wb") as f:
                f.write(png_resp.content)

            json_path = os.path.join(OUT_DIR, f"{filename}.json")
            bbox_data = {
                "taluka_id": taluka_id,
                "taluka_name": taluka_name,
                "date_label": label,
                "year": crisis["year"],
                "month": crisis["month"],
                "dekad": crisis["dekad"],
                "scene_count": scene_count,
                "bounds": {
                    "west": bounds[0], "south": bounds[1],
                    "east": bounds[2], "north": bounds[3]
                }
            }
            with open(json_path, "w") as f:
                json.dump(bbox_data, f, indent=2)

            print(f"  Saved {filename}.png and .json (scenes used: {scene_count})")
            manifest.append({
                "taluka_id": taluka_id, "taluka_name": taluka_name,
                "label": label, "status": "success", "scene_count": scene_count
            })

        except Exception as e:
            print(f"  FAILED: {e}")
            manifest.append({
                "taluka_id": taluka_id, "taluka_name": taluka_name,
                "label": label, "status": "failed", "error": str(e)
            })

# ---------------------------------------------------------
# 6. Save manifest summary
# ---------------------------------------------------------
manifest_df = pd.DataFrame(manifest)
manifest_df.to_csv(os.path.join(OUT_DIR, "_manifest.csv"), index=False)

n_success = (manifest_df["status"] == "success").sum()
n_failed = (manifest_df["status"] == "failed").sum() if "failed" in manifest_df["status"].values else 0
n_nodata = (manifest_df["status"] == "no_data").sum() if "no_data" in manifest_df["status"].values else 0

print(f"\n\nDONE. {n_success} succeeded, {n_failed} failed, {n_nodata} skipped (no data) "
      f"out of {len(manifest)} total.")
print(f"Manifest saved to {OUT_DIR}/_manifest.csv")