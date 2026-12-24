"""
PROJECT KAIROS - Part 6: Pillar 4 - Sub-Taluka Spatial Geostatistics (2002-2024)
Script: 40_subtaluka_geostats_export.py

Extracts intra-Taluka distributional moments (not just the mean) for NDVI
(all years, MODIS) and RVI (2015+ only, Sentinel-1), to capture sub-grid
heterogeneity the Taluka-mean hides.

Variables per Taluka per dekad:
  ndvi_p10_cropland, ndvi_p50_cropland, ndvi_p90_cropland,
  ndvi_intra_taluka_iqr (p90 - p10), ndvi_spatial_obs_var
  rvi_p10_cropland, rvi_p50_cropland, rvi_p90_cropland,
  rvi_intra_taluka_iqr, rvi_spatial_obs_var   (NaN pre-2015, same as
  existing sar_failover_active convention in script 17/22)

Null-safety: if a Taluka has zero valid cropland pixels in a given dekad
(e.g. fully cloud-masked or outside the cropland mask), GEE's stdDev/
percentile reducers return null. Earlier version crashed on Number.pow(null);
this version checks for null first and propagates it honestly as a missing
value instead of crashing the whole yearly export task.

Output: data/processed/geo_omega/subtaluka_geostats_2002_2024.parquet
        (built locally in script 41 after GEE CSVs land, same convention
         as Pillar 3B's 36 -> 37 -> 38 pipeline)

Dispatches yearly ee.batch.Export.table.toDrive tasks.
Output folder: kairos_subtaluka_geostats/

NOTE: Set START_YEAR/END_YEAR to 2023/2023 first for a single-year test
before running the full 2002-2024 range, same as script 17's convention.
"""

import ee
import geopandas as gpd
import json

ee.Initialize(project='arnab1-515615')

# ---------------------------------------------------------
# 1. Load Taluka boundaries (same local-fallback pattern as Parts 2-4, 17)
# ---------------------------------------------------------
GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
gdf = gpd.read_file(GEOJSON_PATH)
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)
print(f"Loaded {talukas.size().getInfo()} Talukas.")

# ---------------------------------------------------------
# 2. Cropland mask (reused exactly from Part 2 / script 17)
# ---------------------------------------------------------
worldcover = ee.ImageCollection("ESA/WorldCover/v200").first()
cropland_mask = worldcover.select("Map").eq(40)

# ---------------------------------------------------------
# 3. Combined reducer chain for Pillar 4
#    mean (for parity/sanity-check vs existing ndvi_cropland) +
#    stdDev (-> spatial_obs_var) + percentile 10/50/90 (-> p10/p50/p90, IQR)
# ---------------------------------------------------------
GEOSTATS_REDUCER = (
    ee.Reducer.mean()
    .combine(ee.Reducer.stdDev(), "", True)
    .combine(ee.Reducer.percentile([10, 50, 90]), "", True)
)


def safe_iqr_var(p10, p90, std):
    """Null-safe IQR and variance computation.
    Returns (iqr, var) as ee computed values; either can be None if the
    underlying reducer output was null (e.g. zero valid pixels in region)."""
    p10_is_null = ee.Algorithms.IsEqual(p10, None)
    p90_is_null = ee.Algorithms.IsEqual(p90, None)
    std_is_null = ee.Algorithms.IsEqual(std, None)

    # Nested If instead of Or(a, b): if p10 is null, result is null;
    # otherwise check p90 too.
    iqr = ee.Algorithms.If(
        p10_is_null,
        None,
        ee.Algorithms.If(
            p90_is_null,
            None,
            ee.Number(p90).subtract(ee.Number(p10))
        )
    )
    var = ee.Algorithms.If(
        std_is_null,
        None,
        ee.Number(std).pow(2)
    )
    return iqr, var


# ---------------------------------------------------------
# 4. NDVI sub-taluka geostats, per dekad (MODIS/061/MOD13Q1, 250m)
#    Mirrors script 17's dekad-window logic exactly.
# ---------------------------------------------------------
def extract_dekad_ndvi_geostats(year, month, dekad):
    if dekad == 1:
        start_day, end_day = 1, 10
    elif dekad == 2:
        start_day, end_day = 11, 20
    else:
        start_day, end_day = 21, 28  # safe floor; MOD13Q1 composite handles month-end

    start = ee.Date.fromYMD(year, month, start_day)
    end = ee.Date.fromYMD(year, month, end_day).advance(1, "day")

    # +-8 day symmetric window, same fix as script 17 v2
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

    def tag(f):
        p10 = f.get("ndvi_cropland_p10")
        p90 = f.get("ndvi_cropland_p90")
        std = f.get("ndvi_cropland_stdDev")
        iqr, var = safe_iqr_var(p10, p90, std)
        return f.set({
            "ndvi_intra_taluka_iqr": iqr,
            "ndvi_spatial_obs_var": var,
            "year": year, "month": month, "dekad": dekad,
        })

    return reduced.map(tag)


# ---------------------------------------------------------
# 5. RVI sub-taluka geostats, per dekad (Sentinel-1, 30m, 2015+ only)
#    Mirrors script 22's RVI computation + null-safe fallback.
# ---------------------------------------------------------
def extract_dekad_rvi_geostats(year, month, dekad):
    if dekad == 1:
        start_day, end_day = 1, 10
    elif dekad == 2:
        start_day, end_day = 11, 20
    else:
        start_day, end_day = 21, 28

    start = ee.Date.fromYMD(year, month, start_day)
    end = ee.Date.fromYMD(year, month, end_day).advance(1, "day")

    s1_window = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    collection_size = s1_window.size()

    def compute_rvi():
        vv_lin = s1_window.select("VV").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean()
        vh_lin = s1_window.select("VH").map(
            lambda img: ee.Image(10).pow(img.divide(10))
        ).mean()
        rvi = vh_lin.multiply(4).divide(vv_lin.add(vh_lin)).rename("sar_rvi_cropland")
        return rvi.updateMask(cropland_mask)

    rvi_image = ee.Image(ee.Algorithms.If(
        collection_size.gt(0),
        compute_rvi(),
        ee.Image.constant(0).rename("sar_rvi_cropland").selfMask()
    ))

    reduced = rvi_image.reduceRegions(
        collection=talukas,
        reducer=GEOSTATS_REDUCER,
        scale=30,
        tileScale=4,
    )

    def tag(f):
        p10 = f.get("sar_rvi_cropland_p10")
        p90 = f.get("sar_rvi_cropland_p90")
        std = f.get("sar_rvi_cropland_stdDev")
        iqr, var = safe_iqr_var(p10, p90, std)
        return f.set({
            "rvi_intra_taluka_iqr": iqr,
            "rvi_spatial_obs_var": var,
            "year": year, "month": month, "dekad": dekad,
        })

    return reduced.map(tag)


# ---------------------------------------------------------
# 6. Build one year's full 36-dekad FeatureCollection (NDVI + RVI joined)
# ---------------------------------------------------------
def build_year_collection(year):
    include_rvi = year >= 2015  # Sentinel-1 availability, same cutoff as script 22/33

    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            ndvi_fc = extract_dekad_ndvi_geostats(year, month, dekad)

            if include_rvi:
                rvi_fc = extract_dekad_rvi_geostats(year, month, dekad)

                def join_rvi(ndvi_feature, rvi_collection=rvi_fc):
                    taluka_id = ndvi_feature.get("taluka_id")
                    match = ee.Feature(
                        rvi_collection.filter(
                            ee.Filter.eq("taluka_id", taluka_id)
                        ).first()
                    )
                    return ndvi_feature.set({
                        "rvi_p10_cropland": match.get("sar_rvi_cropland_p10"),
                        "rvi_p50_cropland": match.get("sar_rvi_cropland_p50"),
                        "rvi_p90_cropland": match.get("sar_rvi_cropland_p90"),
                        "rvi_intra_taluka_iqr": match.get("rvi_intra_taluka_iqr"),
                        "rvi_spatial_obs_var": match.get("rvi_spatial_obs_var"),
                    })

                merged_dekad = ndvi_fc.map(join_rvi)
            else:
                # Pre-2015: strictly NaN for RVI fields, never backfilled/interpolated
                def set_null_rvi(f):
                    return f.set({
                        "rvi_p10_cropland": None,
                        "rvi_p50_cropland": None,
                        "rvi_p90_cropland": None,
                        "rvi_intra_taluka_iqr": None,
                        "rvi_spatial_obs_var": None,
                    })

                merged_dekad = ndvi_fc.map(set_null_rvi)

            all_dekads.append(merged_dekad)

    merged = all_dekads[0]
    for fc in all_dekads[1:]:
        merged = merged.merge(fc)
    return merged


# ---------------------------------------------------------
# 7. Dispatch yearly export tasks
# ---------------------------------------------------------
# TEST FIRST with a single year before running the full range:
START_YEAR = 2023
END_YEAR = 2023

# Once the single-year test succeeds, change to:
# START_YEAR = 2002
# END_YEAR = 2024

print(f"Dispatching {END_YEAR - START_YEAR + 1} yearly export tasks...")

tasks = []
for year in range(START_YEAR, END_YEAR + 1):
    year_fc = build_year_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=year_fc,
        description=f"kairos_subtaluka_geostats_{year}",
        folder="kairos_subtaluka_geostats",
        fileNamePrefix=f"subtaluka_geostats_{year}",
        fileFormat="CSV",
        selectors=[
            "taluka_id", "year", "month", "dekad",
            "ndvi_cropland_mean", "ndvi_cropland_p10", "ndvi_cropland_p50",
            "ndvi_cropland_p90", "ndvi_intra_taluka_iqr", "ndvi_spatial_obs_var",
            "rvi_p10_cropland", "rvi_p50_cropland", "rvi_p90_cropland",
            "rvi_intra_taluka_iqr", "rvi_spatial_obs_var",
        ],
    )
    task.start()
    tasks.append(task)
    print(f"  Started task for {year}: {task.id}")

print(f"\nAll {len(tasks)} tasks dispatched.")
print("Run script 41 (check task status) to monitor.")