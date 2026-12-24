"""
Script: 45_paper_figure_twi_basin_network.py

Day 10, Map 1: Marathwada 30m TWI + Directed Basin Flow Network.

Reads:
  - data/processed/marathwada_talukas_full.geojson
      Boundary geometry + existing centroid_lat/centroid_lon columns.
      Does NOT contain TWI (confirmed: columns are taluka_id,
      taluka_name, district_name, area_km2, centroid_lat, centroid_lon,
      geometry).
  - data/processed/geo_omega/dem_basin_flow_weights_76.json
      Produced by 27_dem_basin_topology.py. Structure:
        {
          "metadata": {...},
          "geomorphic_invariants": { taluka_id: {mean_elev_m, mean_slope_deg,
                                                   mean_flow_acc, twi}, ... },
          "flow_weights": { upstream_taluka_id: {downstream_id: weight}, ... }
        }
      TWI is read from geomorphic_invariants; edges from flow_weights.

Produces:
  - output/figures/twi_basin_flow_network.png (300 dpi, publication-ready)
"""

import json
import os
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
GEOJSON_PATH = "data/processed/marathwada_talukas_full.geojson"
FLOW_WEIGHTS_PATH = "data/processed/geo_omega/dem_basin_flow_weights_76.json"
OUTPUT_PATH = "output/figures/twi_basin_flow_network.png"

MIN_EDGE_WEIGHT = 0.05
ARROW_SCALE_MIN = 0.6
ARROW_SCALE_MAX = 3.5

# ---------------------------------------------------------
# 1. Load Taluka boundaries (centroids already present, no reprojection needed)
# ---------------------------------------------------------
gdf = gpd.read_file(GEOJSON_PATH)

required_cols = {"taluka_id", "centroid_lat", "centroid_lon"}
missing_cols = required_cols - set(gdf.columns)
if missing_cols:
    raise ValueError(f"Missing expected columns in {GEOJSON_PATH}: {missing_cols}")

# ---------------------------------------------------------
# 2. Load Pillar 3A sidecar JSON: geomorphic invariants (incl. TWI) + flow weights
# ---------------------------------------------------------
with open(FLOW_WEIGHTS_PATH, "r") as f:
    sidecar = json.load(f)

geomorphic = sidecar.get("geomorphic_invariants", {})
flow_weights = sidecar.get("flow_weights", {})
metadata = sidecar.get("metadata", {})

print("Sidecar metadata:", json.dumps(metadata, indent=2))

# Merge TWI onto the geodataframe by taluka_id
gdf["twi"] = gdf["taluka_id"].map(
    lambda tid: geomorphic.get(tid, {}).get("twi")
)

n_missing_twi = gdf["twi"].isna().sum()
if n_missing_twi:
    print(f"WARNING: {n_missing_twi} taluka(s) have no TWI value "
          f"(null in geomorphic_invariants, e.g. missing slope/flow_acc "
          f"during Pillar 3A extraction). These will render blank on "
          f"the choropleth.")

# Drop rows with no TWI only for the color-scale bounds, not from the plot itself
twi_valid = gdf["twi"].dropna()
if twi_valid.empty:
    raise ValueError("No taluka has a non-null TWI value — check "
                      f"{FLOW_WEIGHTS_PATH}'s geomorphic_invariants.")

taluka_centroids = {
    row["taluka_id"]: (row["centroid_lon"], row["centroid_lat"])
    for _, row in gdf.iterrows()
}

# ---------------------------------------------------------
# 3. Validate flow weights sum to ~1.0 (re-check locally; 27_dem_basin_topology.py
#    already validated this at write time per metadata, but confirm here too)
# ---------------------------------------------------------
bad_sums = []
for taluka_id, edges in flow_weights.items():
    total = sum(edges.values())
    if not np.isclose(total, 1.0, atol=1e-2):
        bad_sums.append((taluka_id, total))

if bad_sums:
    print("WARNING: the following talukas have outgoing weights that do "
          "not sum to 1.0:")
    for taluka_id, total in bad_sums:
        print(f"  {taluka_id}: sum = {total:.4f}")
else:
    print("All outgoing flow weights sum to ~1.0. OK.")

print(f"dag_valid_zero_cycles (from source metadata): "
      f"{metadata.get('dag_valid_zero_cycles')}")

# ---------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 14), dpi=300)

twi_min, twi_max = twi_valid.min(), twi_valid.max()
gdf.plot(
    column="twi",
    cmap="YlGnBu",
    linewidth=0.6,
    edgecolor="#444444",
    ax=ax,
    legend=False,
    vmin=twi_min,
    vmax=twi_max,
    missing_kwds={"color": "#dddddd", "hatch": "///", "label": "No TWI data"},
)

sm = ScalarMappable(cmap="YlGnBu", norm=Normalize(vmin=twi_min, vmax=twi_max))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label("Topographic Wetness Index (TWI)", fontsize=11)

missing_centroids = set()
drawn_edges = 0
for u, edges in flow_weights.items():
    if u not in taluka_centroids:
        missing_centroids.add(u)
        continue
    x0, y0 = taluka_centroids[u]
    for v, w in edges.items():
        if w < MIN_EDGE_WEIGHT:
            continue
        if v not in taluka_centroids:
            missing_centroids.add(v)
            continue
        x1, y1 = taluka_centroids[v]

        lw = ARROW_SCALE_MIN + w * (ARROW_SCALE_MAX - ARROW_SCALE_MIN)
        ax.annotate(
            "",
            xy=(x1, y1), xycoords="data",
            xytext=(x0, y0), textcoords="data",
            arrowprops=dict(
                arrowstyle="-|>",
                color="#8B0000",
                lw=lw,
                alpha=0.55 + 0.4 * w,
                shrinkA=8, shrinkB=8,
                mutation_scale=14,
            ),
        )
        drawn_edges += 1

if missing_centroids:
    print(f"WARNING: {len(missing_centroids)} taluka_id(s) referenced in "
          f"flow_weights not found in {GEOJSON_PATH}: {sorted(missing_centroids)}")

print(f"Drew {drawn_edges} directed flow edges (weight >= {MIN_EDGE_WEIGHT}).")

for _, row in gdf.iterrows():
    label = row["taluka_name"] if "taluka_name" in gdf.columns else row["taluka_id"]
    ax.annotate(
        label,
        xy=(row["centroid_lon"], row["centroid_lat"]),
        fontsize=4.5, ha="center", va="center", color="#111111", alpha=0.75,
    )

flow_proxy = mpatches.FancyArrow(0, 0, 1, 0, width=0.001, color="#8B0000", alpha=0.75)
ax.legend(
    [flow_proxy],
    ["Directed basin flow (Godavari / Purna / Manjara / Sina corridors)"],
    loc="lower left", fontsize=9, frameon=True,
)

ax.set_title(
    "Marathwada: 30m Topographic Wetness Index & Directed Basin Flow Network\n"
    "(Copernicus GLO-30 DEM + WWF HydroSHEDS, Pillar 3A)",
    fontsize=14, pad=14,
)
ax.set_axis_off()

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"\nSaved: {OUTPUT_PATH}")