import ee
import json
import geopandas as gpd

ee.Initialize(project='arnab1-515615')

# Load Taluka boundaries (local-fallback pattern from Parts 2-3)
gdf = gpd.read_file("data/processed/marathwada_talukas_full.geojson")
geojson_dict = json.loads(gdf.to_json())
talukas = ee.FeatureCollection(geojson_dict)

def extract_dekad(year, month, dekad):
    start_day = 1 if dekad == 1 else (11 if dekad == 2 else 21)
    start = ee.Date.fromYMD(year, month, start_day)
    end = start.advance(10, "day") if dekad < 3 else ee.Date.fromYMD(year, month, 1).advance(1, "month")

    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end)

    t_mean = era5.select("temperature_2m").mean().subtract(273.15).rename("tmean_c")
    t_max = era5.select("temperature_2m_max").max().subtract(273.15).rename("tmax_c")
    td_mean = era5.select("dewpoint_temperature_2m").mean().subtract(273.15).rename("td_c")
    pet_sum = era5.select("potential_evaporation_sum").sum().abs().multiply(1000).rename("pet_mm")
    sm_rz = (
        era5.select("volumetric_soil_water_layer_1").mean().multiply(0.25)
        .add(era5.select("volumetric_soil_water_layer_2").mean().multiply(0.75))
        .rename("sm_rz_m3m3")
    )

    stack = ee.Image.cat([t_mean, t_max, td_mean, pet_sum, sm_rz])

    return stack.reduceRegions(
        collection=talukas,
        reducer=ee.Reducer.mean(),
        scale=1000,
        tileScale=4
    ).map(lambda f: f.set({"year": year, "month": month, "dekad": dekad}))

def build_year_feature_collection(year):
    all_dekads = []
    for month in range(1, 13):
        for dekad in range(1, 4):
            all_dekads.append(extract_dekad(year, month, dekad))
    merged = ee.FeatureCollection(all_dekads).flatten()
    return merged

years = list(range(1981, 2025))  # 1981..2024 inclusive
tasks = []

for year in years:
    fc = build_year_feature_collection(year)
    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=f"era5_dekadal_{year}",
        folder="kairos_era5_dekadal",
        fileNamePrefix=f"era5_dekadal_{year}",
        fileFormat="CSV"
    )
    task.start()
    tasks.append((year, task))
    print(f"Started export task for year {year}")

print(f"\nTotal tasks dispatched: {len(tasks)}")
print("Monitor progress with scripts/15_check_era5_tasks.py")