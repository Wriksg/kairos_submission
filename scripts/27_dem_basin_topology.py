"""
KAIROS-GEO-Omega — Pillar 3A
30m DEM Hydrological Topology + Directed Flow-Weighted Adjacency

Reads:  data/processed/marathwada_talukas_full.geojson   (READ-ONLY)
Writes: data/processed/geo_omega/dem_basin_flow_weights_76.json   (NEW, sidecar)

Zero-disruption contract:
  - Never opens/writes kairos_raw_dekadal.parquet
  - Never modifies any existing geojson
  - Only output is the new sidecar JSON below
"""

import os
import json
import ee
import geopandas as gpd
import numpy as np
from collections import defaultdict

# ------------------------------------------------------------------
# 0. Paths
# ------------------------------------------------------------------
PROCESSED_DIR = os.path.join("data", "processed")
GEO_OMEGA_DIR = os.path.join(PROCESSED_DIR, "geo_omega")
os.makedirs(GEO_OMEGA_DIR, exist_ok=True)

BOUNDARY_PATH = os.path.join(PROCESSED_DIR, "marathwada_talukas_full.geojson")
OUT_PATH = os.path.join(GEO_OMEGA_DIR, "dem_basin_flow_weights_76.json")

# ------------------------------------------------------------------
# 1. Init Earth Engine (already authenticated per your setup)
# ------------------------------------------------------------------
ee.Initialize(project='arnab1-515615')

# ------------------------------------------------------------------
# 2. Load taluka boundaries (read-only)
# ------------------------------------------------------------------
print(f"Loading boundaries from {BOUNDARY_PATH} ...")
talukas = gpd.read_file(BOUNDARY_PATH)

assert "taluka_id" in talukas.columns, "taluka_id column missing in geojson"
assert talukas["taluka_id"].nunique() == 76, (
    f"Expected 76 talukas, found {talukas['taluka_id'].nunique()}"
)
print(f"Loaded {len(talukas)} taluka polygons.")

# Reproject to a metric CRS for correct centroid/elevation sampling in GEE
# (EE handles geometry in WGS84, so keep a WGS84 copy for export, but use
# an equal-area CRS only for internal adjacency geometry checks)
talukas_wgs84 = talukas.to_crs(epsg=4326)

# ------------------------------------------------------------------
# 3. Per-Taluka geomorphic invariants from GLO-30 DEM
# ------------------------------------------------------------------
dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic()
slope = ee.Terrain.slope(dem)

# HydroSHEDS flow accumulation (15 arc-second resolution)
flow_acc = ee.Image("WWF/HydroSHEDS/15ACC").select("b1")

def taluka_to_ee_feature(row):
    geom_json = json.loads(gpd.GeoSeries([row.geometry]).to_json())["features"][0]["geometry"]
    return ee.Feature(ee.Geometry(geom_json), {"taluka_id": row["taluka_id"]})

print("Building EE FeatureCollection from taluka geometries ...")
ee_features = [taluka_to_ee_feature(row) for _, row in talukas_wgs84.iterrows()]
fc = ee.FeatureCollection(ee_features)

print("Reducing DEM / slope / flow accumulation per taluka (this calls out to GEE) ...")
combined_img = dem.rename("elev_m").addBands(slope.rename("slope_deg")).addBands(
    flow_acc.rename("flow_acc")
)

reduced = combined_img.reduceRegions(
    collection=fc,
    reducer=ee.Reducer.mean(),
    scale=30,
    tileScale=4,
)

reduced_list = reduced.getInfo()["features"]

geomorphic = {}
for feat in reduced_list:
    props = feat["properties"]
    tid = props["taluka_id"]
    mean_elev = props.get("elev_m")
    mean_slope = props.get("slope_deg")
    mean_flow_acc = props.get("flow_acc")
    geomorphic[tid] = {
        "mean_elev_m": mean_elev,
        "mean_slope_deg": mean_slope,
        "mean_flow_acc": mean_flow_acc,
    }

print(f"Computed geomorphic invariants for {len(geomorphic)} talukas.")

# ------------------------------------------------------------------
# 4. TWI per taluka: TWI = ln( alpha_upslope / tan(beta) )
#    alpha_upslope proxied by flow accumulation (specific catchment area proxy)
#    beta = slope in radians; guard against tan(0) with a small epsilon
# ------------------------------------------------------------------
EPS = 1e-4
for tid, vals in geomorphic.items():
    slope_deg = vals["mean_slope_deg"]
    flow_acc_val = vals["mean_flow_acc"]
    if slope_deg is None or flow_acc_val is None:
        vals["twi"] = None
        continue
    slope_rad = np.radians(max(slope_deg, EPS))
    alpha = max(flow_acc_val, EPS)
    vals["twi"] = float(np.log(alpha / np.tan(slope_rad)))

# ------------------------------------------------------------------
# 5. Adjacency detection (shared boundary) using full-precision geometry
# ------------------------------------------------------------------
print("Detecting taluka adjacency pairs (shared boundary touches) ...")
sindex = talukas_wgs84.sindex
adjacency_pairs = []

for i, row_u in talukas_wgs84.iterrows():
    possible = list(sindex.intersection(row_u.geometry.bounds))
    for j in possible:
        if j == i:
            continue
        row_v = talukas_wgs84.iloc[j]
        if row_u.geometry.touches(row_v.geometry) or row_u.geometry.intersects(row_v.geometry):
            if row_u.geometry.boundary.intersects(row_v.geometry.boundary):
                pair = tuple(sorted([row_u["taluka_id"], row_v["taluka_id"]]))
                adjacency_pairs.append(pair)

adjacency_pairs = sorted(set(adjacency_pairs))
print(f"Found {len(adjacency_pairs)} unique adjacent taluka pairs.")

# ------------------------------------------------------------------
# 6. Directed flow weights: higher elevation -> lower elevation
#    Weight = proportional to the downstream taluka's flow accumulation
#    share among all downstream neighbors of the upstream taluka.
#    This is a first-pass physical proxy; refined in QA if DAG check fails.
# ------------------------------------------------------------------
outgoing = defaultdict(list)

for u, v in adjacency_pairs:
    elev_u = geomorphic.get(u, {}).get("mean_elev_m")
    elev_v = geomorphic.get(v, {}).get("mean_elev_m")
    if elev_u is None or elev_v is None:
        continue
    if elev_u > elev_v:
        upstream, downstream = u, v
    elif elev_v > elev_u:
        upstream, downstream = v, u
    else:
        continue  # equal elevation: no directed edge, avoid false cycle
    downstream_flow_acc = geomorphic.get(downstream, {}).get("mean_flow_acc", 0.0) or 0.0
    outgoing[upstream].append((downstream, downstream_flow_acc))

flow_weights = {}
for upstream, targets in outgoing.items():
    total_flow = sum(f for _, f in targets)
    if total_flow <= 0:
        # equal split fallback if flow accumulation data is missing/zero
        n = len(targets)
        flow_weights[upstream] = {d: round(1.0 / n, 6) for d, _ in targets}
    else:
        flow_weights[upstream] = {
            d: round(f / total_flow, 6) for d, f in targets
        }

# ------------------------------------------------------------------
# 7. Validate: outgoing weights sum to 1.0, zero self-loops
# ------------------------------------------------------------------
print("Validating outgoing weight sums ...")
bad = []
for u, targets in flow_weights.items():
    s = sum(targets.values())
    if abs(s - 1.0) > 1e-3:
        bad.append((u, s))
if bad:
    print("WARNING: these talukas do not sum to 1.0:", bad)
else:
    print("All outgoing weight sums OK (within 1e-3 of 1.0).")

# ------------------------------------------------------------------
# 8. Cycle check (DAG validity) — simple DFS
# ------------------------------------------------------------------
def has_cycle(graph):
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {node: WHITE for node in graph}
    for node in graph:
        if node not in color:
            color[node] = WHITE

    def visit(node, stack):
        color[node] = GRAY
        for neighbor in graph.get(node, {}):
            if color.get(neighbor, WHITE) == GRAY:
                return True
            if color.get(neighbor, WHITE) == WHITE:
                if visit(neighbor, stack + [neighbor]):
                    return True
        color[node] = BLACK
        return False

    for node in list(graph.keys()):
        if color[node] == WHITE:
            if visit(node, [node]):
                return True
    return False

cycle_found = has_cycle(flow_weights)
print(f"Cycle detected: {cycle_found}  (should be False for a valid DAG)")

# ------------------------------------------------------------------
# 9. Assemble final sidecar JSON
# ------------------------------------------------------------------
output = {
    "metadata": {
        "pillar": "3A - DEM Hydrological Topology",
        "source_dem": "COPERNICUS/DEM/GLO30",
        "source_flow_acc": "WWF/HydroSHEDS/15ACC",
        "boundary_source": "marathwada_talukas_full.geojson",
        "n_talukas": len(geomorphic),
        "n_adjacency_pairs": len(adjacency_pairs),
        "dag_valid_zero_cycles": not cycle_found,
    },
    "geomorphic_invariants": geomorphic,
    "flow_weights": flow_weights,
}

with open(OUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nWrote {OUT_PATH}")
print(f"Talukas with outgoing edges: {len(flow_weights)} / {len(geomorphic)}")