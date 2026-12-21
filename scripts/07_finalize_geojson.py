import geopandas as gpd
import os

gdf = gpd.read_file("data/processed/marathwada_talukas_full.geojson")

# Fix any invalid geometries (self-intersections etc.)
gdf["geometry"] = gdf["geometry"].make_valid()

# District code mapping (3-letter abbreviation used in taluka_id)
district_codes = {
    "Chhatrapati Sambhajinagar": "CSN",
    "Jalna": "JAL",
    "Parbhani": "PAR",
    "Hingoli": "HIN",
    "Beed": "BID",
    "Nanded": "NAN",
    "Latur": "LAT",
    "Dharashiv": "DHA",
}

gdf = gdf.sort_values(["district_name", "taluka_name"]).reset_index(drop=True)

gdf["taluka_id"] = ""
for dist_name, code in district_codes.items():
    mask = gdf["district_name"] == dist_name
    count = mask.sum()
    ids = [f"MH_{code}_{str(i+1).zfill(2)}" for i in range(count)]
    gdf.loc[mask, "taluka_id"] = ids

gdf_utm = gdf.to_crs(epsg=32643)
gdf["area_km2"] = gdf_utm.geometry.area / 1_000_000
centroids_utm = gdf_utm.geometry.centroid
centroids_wgs84 = centroids_utm.to_crs(epsg=4326)
gdf["centroid_lon"] = centroids_wgs84.x
gdf["centroid_lat"] = centroids_wgs84.y

gdf = gdf.to_crs(epsg=4326)
gdf = gdf[["taluka_id", "taluka_name", "district_name", "area_km2", "centroid_lat", "centroid_lon", "geometry"]]

print("Final check — total rows:", len(gdf))
print("\nTotal area (km2):", round(gdf["area_km2"].sum(), 1), "(spec says ~64,813 km2)")

gdf.to_file("data/processed/marathwada_talukas_full.geojson", driver="GeoJSON")
print("\nSaved: data/processed/marathwada_talukas_full.geojson")

for tolerance in [0.001, 0.003, 0.005, 0.008, 0.01, 0.015]:
    gdf_web = gdf.copy()
    gdf_web["geometry"] = gdf_web["geometry"].simplify(tolerance=tolerance, preserve_topology=True)
    gdf_web.to_file("data/processed/marathwada_talukas_web.geojson", driver="GeoJSON")
    size_kb = os.path.getsize("data/processed/marathwada_talukas_web.geojson") / 1024
    print(f"Tolerance {tolerance}: {size_kb:.1f} KB")
    if size_kb < 250:
        print(f"-> Under 250 KB target, keeping tolerance={tolerance}")
        break
else:
    print("-> Still over 250 KB even at highest tested tolerance.")