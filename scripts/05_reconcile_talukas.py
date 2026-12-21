import geopandas as gpd

gdf = gpd.read_file("data/processed/all_talukas_with_district.geojson")

# CRITICAL FIX: filter by state too, not just district name (avoids Bihar's Aurangabad)
maha = gdf[gdf["ST_NM"] == "Maharashtra"].copy()

marathwada_districts = [
    "Aurangabad", "Jalna", "Parbhani", "Hingoli",
    "Bid", "Nanded", "Latur", "Osmanabad"
]
marathwada = maha[maha["DISTRICT"].isin(marathwada_districts)].copy()
print("Marathwada Talukas found (state-filtered):", len(marathwada))

for d in sorted(marathwada["DISTRICT"].unique()):
    sub = marathwada[marathwada["DISTRICT"] == d]
    print(f"\n{d} ({len(sub)}):", sorted(sub["shapeName"].tolist()))

# Search specifically for "Kinwat" anywhere in Maharashtra, regardless of assigned district
print("\n--- Searching for 'Kinwat' anywhere in Maharashtra ---")
kinwat_search = maha[maha["shapeName"].str.contains("Kinwat", case=False, na=False)]
print(kinwat_search[["shapeName", "DISTRICT", "ST_NM"]])

# Search for "Renapur" to see which district it's really in
print("\n--- Searching for 'Renapur' anywhere in Maharashtra ---")
renapur_search = maha[maha["shapeName"].str.contains("Renapur", case=False, na=False)]
print(renapur_search[["shapeName", "DISTRICT", "ST_NM"]])