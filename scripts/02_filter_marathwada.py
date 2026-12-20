import geopandas as gpd

gpkg_path = "data/raw/gadm41_IND.gpkg"

# Load Taluka-level layer
gdf = gpd.read_file(gpkg_path, layer="ADM_ADM_3")

# Filter to Maharashtra state
maha = gdf[gdf["NAME_1"] == "Maharashtra"].copy()
print("Maharashtra Talukas total:", len(maha))
print("\nUnique district names in Maharashtra (NAME_2):")
print(sorted(maha["NAME_2"].unique()))

# Our 8 target Marathwada districts (per project spec)
marathwada_districts = [
    "Aurangabad",       # may show as Chhatrapati Sambhajinagar in newer data
    "Jalna",
    "Parbhani",
    "Hingoli",
    "Bid",              # GADM sometimes spells Beed as "Bid"
    "Nanded",
    "Latur",
    "Osmanabad",        # may show as Dharashiv in newer data
]

marathwada = maha[maha["NAME_2"].isin(marathwada_districts)].copy()
print("\nMarathwada Talukas found:", len(marathwada))
print("\nDistricts matched:", sorted(marathwada["NAME_2"].unique()))
print("\nTaluka names per district:")
for d in sorted(marathwada["NAME_2"].unique()):
    talukas = sorted(marathwada[marathwada["NAME_2"] == d]["NAME_3"].tolist())
    print(f"  {d} ({len(talukas)}):", talukas)