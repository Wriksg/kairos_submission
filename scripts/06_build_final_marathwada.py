import geopandas as gpd

gdf = gpd.read_file("data/processed/all_talukas_with_district.geojson")
maha = gdf[gdf["ST_NM"] == "Maharashtra"].copy()

marathwada_districts = [
    "Aurangabad", "Jalna", "Parbhani", "Hingoli",
    "Bid", "Nanded", "Latur", "Osmanabad"
]
marathwada = maha[maha["DISTRICT"].isin(marathwada_districts)].copy()

# --- Manual overrides: known border-precision misassignments ---
# Kinwat's centroid falls in Yavatmal, but it is officially a Nanded Taluka
kinwat = maha[(maha["shapeName"] == "Kinwat") & (maha["DISTRICT"] == "Yavatmal")].copy()
kinwat["DISTRICT"] = "Nanded"

# Renapur's centroid falls in Bid, but it is officially a Latur Taluka
# First remove the mis-tagged Renapur from the Bid-filtered set, then add it back correctly
marathwada = marathwada[~((marathwada["shapeName"] == "Renapur") & (marathwada["DISTRICT"] == "Bid"))]
renapur_fixed = maha[(maha["shapeName"] == "Renapur") & (maha["DISTRICT"] == "Bid")].copy()
renapur_fixed["DISTRICT"] = "Latur"

# Combine everything
final = gpd.GeoDataFrame(
    __import__("pandas").concat([marathwada, kinwat, renapur_fixed], ignore_index=True),
    crs=marathwada.crs
)

# --- Standardize naming: legacy -> official names per project spec ---
district_rename = {
    "Aurangabad": "Chhatrapati Sambhajinagar",
    "Bid": "Beed",
    "Osmanabad": "Dharashiv",
}
final["district_name"] = final["DISTRICT"].replace(district_rename)

taluka_rename = {
    "Jafferabad": "Jafrabad",
    "Aundha (Nagnath)": "Aundha Nagnath",
    "Bid": "Beed",
    "Manjlegaon": "Majalgaon",
    "Shirur (Kasar)": "Shirur Kasar",
    "Mahoor": "Mahur",
    "Naigaon (Khairgaon)": "Naigaon",
    "Shirur-Anantpal": "Shirur Anantpal",
    "Osmanabad": "Dharashiv",
    "Ambejogai": "Ambajogai",
}
final["taluka_name"] = final["shapeName"].replace(taluka_rename)

print("Total Talukas:", len(final))
for d in sorted(final["district_name"].unique()):
    sub = final[final["district_name"] == d]
    print(f"\n{d} ({len(sub)}):", sorted(sub["taluka_name"].tolist()))

# Save final clean output
keep_cols = ["taluka_name", "district_name", "geometry"]
final_clean = final[keep_cols].copy()
final_clean.to_file("data/processed/marathwada_talukas_full.geojson", driver="GeoJSON")
print("\nSaved: data/processed/marathwada_talukas_full.geojson")