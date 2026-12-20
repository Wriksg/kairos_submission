import geopandas as gpd

# Update this path to wherever you saved the downloaded .gpkg file
gpkg_path = "data/raw/gadm41_IND.gpkg"

import fiona
layers = fiona.listlayers(gpkg_path)
print("Available layers in the GeoPackage:", layers)

# Load the most detailed layer (usually ADM_ADM_3 = district/taluka level)
gdf = gpd.read_file(gpkg_path, layer=layers[-1])
print("\nColumns:", gdf.columns.tolist())
print("\nTotal rows:", len(gdf))
print("\nSample rows:")
print(gdf.head())