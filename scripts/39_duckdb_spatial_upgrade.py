"""
Script 39: DuckDB Spatial + GeoParquet upgrade (Part 7)
Reads:  data/processed/marathwada_talukas_full.geojson        (READ-ONLY)
Writes: data/processed/marathwada_talukas_full.parquet        (GeoParquet v1.1)

Purpose: upgrade local post-processing from Pandas/GeoPandas loops to
DuckDB Spatial + GeoParquet for fast (<200ms) offline spatial queries,
matching Part 10's QA requirement. Does NOT touch marathwada_talukas_web.geojson
or kairos_raw_dekadal.parquet — this is an additive sidecar export only.
"""

import os
import time
import geopandas as gpd
import duckdb

PROCESSED_DIR = os.path.join("data", "processed")
GEO_OMEGA_DIR = os.path.join(PROCESSED_DIR, "geo_omega")

BOUNDARY_PATH = os.path.join(PROCESSED_DIR, "marathwada_talukas_full.geojson")
OUT_PARQUET_PATH = os.path.join(PROCESSED_DIR, "marathwada_talukas_full.parquet")

# ------------------------------------------------------------------
# 1. Load existing geojson (read-only, untouched)
# ------------------------------------------------------------------
print(f"Loading {BOUNDARY_PATH} ...")
talukas = gpd.read_file(BOUNDARY_PATH)

assert "taluka_id" in talukas.columns, "taluka_id column missing in geojson"
assert talukas["taluka_id"].nunique() == 76, (
    f"Expected 76 talukas, found {talukas['taluka_id'].nunique()}"
)
print(f"Loaded {len(talukas)} taluka polygons, columns: {list(talukas.columns)}")

talukas_wgs84 = talukas.to_crs(epsg=4326)

# ------------------------------------------------------------------
# 2. Export as GeoParquet v1.1
#    (geopandas >= 0.14 writes GeoParquet 1.1 metadata by default when
#     pyarrow is available; schema_version pins it explicitly)
# ------------------------------------------------------------------
print(f"Writing GeoParquet v1.1 to {OUT_PARQUET_PATH} ...")
talukas_wgs84.to_parquet(
    OUT_PARQUET_PATH,
    engine="pyarrow",
    schema_version="1.1.0",
    index=False,
)
print("GeoParquet export complete.")

# ------------------------------------------------------------------
# 3. Verify: load the same file back via DuckDB Spatial and time it
# ------------------------------------------------------------------
print("\nVerifying with DuckDB Spatial ...")

con = duckdb.connect(database=":memory:")
con.execute("INSTALL spatial;")
con.execute("LOAD spatial;")

parquet_path_sql = OUT_PARQUET_PATH.replace(os.sep, '/')

start = time.perf_counter()
result = con.execute(f"""
    SELECT taluka_id, taluka_name, district_name, area_km2
    FROM read_parquet('{parquet_path_sql}')
    ORDER BY taluka_id
""").fetchall()
elapsed_ms = (time.perf_counter() - start) * 1000

print(f"DuckDB query returned {len(result)} rows in {elapsed_ms:.2f} ms")
assert len(result) == 76, f"Expected 76 rows back from DuckDB, got {len(result)}"
assert elapsed_ms < 200, (
    f"Part 10 requires < 200ms load time; got {elapsed_ms:.2f} ms "
    f"(check Wi-Fi is actually off / no network round-trip is sneaking in)"
)
print(f"✅ Part 10 offline-speed requirement met ({elapsed_ms:.2f} ms < 200 ms)")

# ------------------------------------------------------------------
# 4. Quick spatial sanity check — confirm geometry round-trips correctly
#    by running an actual spatial predicate, not just a flat column read
#    (geometry column is already native DuckDB GEOMETRY type from
#    GeoParquet metadata — no need to unwrap WKB manually)
# ------------------------------------------------------------------
start = time.perf_counter()
spatial_check = con.execute(f"""
    SELECT COUNT(*) AS n
    FROM read_parquet('{parquet_path_sql}')
    WHERE ST_IsValid(geometry)
""").fetchone()
elapsed_ms = (time.perf_counter() - start) * 1000

print(f"Spatial validity check: {spatial_check[0]}/76 valid geometries "
      f"in {elapsed_ms:.2f} ms")
assert spatial_check[0] == 76, "Not all 76 geometries are valid in DuckDB Spatial"

con.close()

print("\n✅ Part 7 complete:")
print(f"   - {OUT_PARQUET_PATH} written (GeoParquet v1.1)")
print(f"   - marathwada_talukas_full.geojson untouched (read-only)")
print(f"   - DuckDB Spatial round-trip verified: 76/76 rows, 76/76 valid geometries")
print(f"   - Query speed: {elapsed_ms:.2f} ms (well under Part 10's 200ms bar)")