import json
import time
import requests
import geopandas as gpd
import pandas as pd

# Load Taluka centroids
talukas = gpd.read_file("data/processed/marathwada_talukas_full.geojson")
talukas_df = talukas[["taluka_id", "taluka_name", "centroid_lat", "centroid_lon"]].copy()

# Load reservoirs
with open("data/raw/reservoirs_marathwada.json") as f:
    reservoirs = json.load(f)

OSRM_BASE_URL = "http://router.project-osrm.org/route/v1/driving"

def get_route(lon1, lat1, lon2, lat2):
    """Query public OSRM demo server for driving distance/duration between two points."""
    url = f"{OSRM_BASE_URL}/{lon1},{lat1};{lon2},{lat2}"
    params = {"overview": "false"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        if data.get("code") == "Ok":
            route = data["routes"][0]
            return route["distance"] / 1000.0, route["duration"] / 60.0  # km, minutes
        else:
            return None, None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None, None

results = []
failures = []

total_pairs = len(reservoirs) * len(talukas_df)
count = 0

for r in reservoirs:
    for _, t in talukas_df.iterrows():
        count += 1
        dist_km, duration_min = get_route(r["lon"], r["lat"], t["centroid_lon"], t["centroid_lat"])

        if dist_km is None:
            failures.append({"reservoir_id": r["id"], "taluka_id": t["taluka_id"]})
        else:
            results.append({
                "reservoir_id": r["id"],
                "taluka_id": t["taluka_id"],
                "distance_km": round(dist_km, 2),
                "duration_min": round(duration_min, 1),
            })

        if count % 20 == 0:
            print(f"Progress: {count}/{total_pairs}")

        time.sleep(0.3)  # be polite to the free public server, avoid rate limiting

# Save results
df = pd.DataFrame(results)
df.to_csv("data/processed/reservoir_road_matrix.csv", index=False)

print("\n--- SUMMARY ---")
print("Total pairs attempted:", total_pairs)
print("Successful:", len(results))
print("Failed:", len(failures))
if len(df) > 0:
    print("Min distance (km):", df["distance_km"].min())
    print("Max distance (km):", df["distance_km"].max())
    print("Mean distance (km):", round(df["distance_km"].mean(), 1))

if failures:
    with open("data/processed/osrm_failures.log", "w") as f:
        for fail in failures:
            f.write(f"{fail['reservoir_id']} -> {fail['taluka_id']}\n")
    print(f"\n{len(failures)} failures logged to data/processed/osrm_failures.log")

print("\nSaved: data/processed/reservoir_road_matrix.csv")