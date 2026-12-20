import geopandas as gpd

# Load Taluka-level polygons (no state/district info)
talukas = gpd.read_file("data/raw/geoBoundaries-IND-ADM3_simplified.geojson")
print("Talukas loaded:", len(talukas))

# Load district-level polygons (has state/district names)
districts = gpd.read_file("data/raw/districts_2011/2011_Dist.shp")
print("Districts loaded:", len(districts))

# Ensure both are in the same CRS before spatial operations
talukas = talukas.to_crs(districts.crs)

# Compute Taluka centroids (used only to determine which district contains each Taluka)
talukas["centroid"] = talukas.geometry.centroid
centroids_gdf = gpd.GeoDataFrame(
    talukas.drop(columns="geometry"),
    geometry=talukas["centroid"],
    crs=talukas.crs
)

# Spatial join: find which district polygon contains each Taluka centroid
joined = gpd.sjoin(
    centroids_gdf,
    districts[["DISTRICT", "ST_NM", "geometry"]],
    how="left",
    predicate="within"
)

# Reattach original Taluka polygon geometry (not the centroid) for the final output
joined = joined.drop(columns=["geometry", "index_right"])
result = talukas.drop(columns="centroid").merge(
    joined[["DISTRICT", "ST_NM"]],
    left_index=True,
    right_index=True
)

print("\nJoined rows:", len(result))
print("Rows with no district match:", result["DISTRICT"].isna().sum())

# Filter to Maharashtra
maha = result[result["ST_NM"] == "Maharashtra"].copy()
print("\nMaharashtra Talukas found:", len(maha))
print("Unique Maharashtra districts found:", sorted(maha["DISTRICT"].dropna().unique()))

# Our 8 target Marathwada districts
marathwada_districts = [
    "Aurangabad", "Jalna", "Parbhani", "Hingoli",
    "Bid", "Nanded", "Latur", "Osmanabad"
]

marathwada = maha[maha["DISTRICT"].isin(marathwada_districts)].copy()
print("\nMarathwada Talukas found:", len(marathwada))
for d in sorted(marathwada["DISTRICT"].unique()):
    sub = marathwada[marathwada["DISTRICT"] == d]
    print(f"  {d} ({len(sub)}):", sorted(sub["shapeName"].tolist()))

# Save intermediate result for next step
result.to_file("data/processed/all_talukas_with_district.geojson", driver="GeoJSON")
print("\nSaved: data/processed/all_talukas_with_district.geojson")