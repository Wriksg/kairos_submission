import geopandas as gpd

path = "data/raw/geoBoundaries-IND-ADM3_simplified.geojson"
gdf = gpd.read_file(path)

print("Total rows:", len(gdf))
print("\nColumns:", gdf.columns.tolist())
print("\nSample rows:")
print(gdf.head())