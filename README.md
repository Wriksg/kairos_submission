# PROJECT KAIROS — Geospatial & Satellite Data Pipeline

**Engineer:** Arnab (Geospatial & Satellite Data Engineer)
**Branch:** `geospatial-engineer-part2-4`

## Overview
This PR delivers the complete geospatial and satellite data foundation for PROJECT KAIROS's drought forecasting system across Marathwada Division (8 districts, 76 Talukas, Maharashtra).

## What's included

### 1. Administrative Boundaries (76-Taluka GeoJSON)
- Clean, canonically-IDed boundaries for all 76 Talukas, verified exactly against the official project spec (district-by-district Taluka counts match: Beed 11, Chh. Sambhajinagar 9, Dharashiv 8, Hingoli 5, Jalna 8, Latur 10, Nanded 16, Parbhani 9).
- Built by combining geoBoundaries (ADM3 polygons) with DataMeet's district shapefile via spatial join, after GADM and DataMeet alone proved incomplete for Indian sub-district data.
- Resolved a cross-state name collision (Maharashtra vs Bihar "Aurangabad") and two border-precision misassignments (Kinwat, Renapur).
- Total area verified: 64,876.1 km² vs spec's ~64,813 km² (0.1% deviation).
- Files: `marathwada_talukas_full.geojson` (full precision), `marathwada_talukas_web.geojson` (225.8 KB, browser-optimized).

### 2. ESA WorldCover Cropland Masking
- Per-Taluka cropland exposure (`cropland_km2`, `cropland_pct`) from ESA WorldCover v200 (2021), 10m native resolution.
- Range 52.98%–94.11%, mean 79.56% — consistent with Marathwada's rainfed agricultural profile.
- File: `data/raw/cropland_stats.csv`.

### 3. CHIRPS Dekadal Rainfall (1981–2024)
- 44 years of daily rainfall aggregated to exact 10-day dekads: `rain_mm`, `dry_days`, `max_dry_spell_days`.
- 120,384 rows, zero NaNs, monsoon seasonality validated (Jul–Aug mean 70.12mm vs Dec–Jan mean 1.23mm).

### 4. ERA5-Land Dekadal Meteorology (1981–2024)
- Temperature, dewpoint, PET, and root-zone soil moisture per dekad.
- 120,384 rows, physical consistency checks passed (`td_c ≤ tmean_c ≤ tmax_c` holds for 100% of rows).

### 5. MODIS Optical Canopy / NDVI (2002–2024)
- Cropland-masked NDVI with cloud-missingness audit, 62,928 rows.
- Validates the core premise behind the SAR cloud-failover engine: monsoon-season cloud missingness averages 68.27% (Jul–Aug) vs 0.01–0.03% in winter/summer.

### 6. Sentinel-1 SAR Cloud-Failover (2015–2024)
- Diagnostic radar vegetation index (RVI) time series, 27,360 rows, strictly tagged `post_2015_diagnostic` to prevent ML training leakage.
- 15 village-level 10m stress overlay images for 5 high-impact drought Talukas.
- **Known limitation documented:** no real Sentinel-1 coverage exists for Aug 2015 (confirmed via direct scene-count query) — substituted with 2016-10-d2 as the earliest reliable crisis-period dekad with real data.

### 7. NOAA Teleconnections + WorldPop Exposure
- Dekadal ONI (Niño 3.4) and DMI (Indian Ocean Dipole) indices, 1,584 rows, zero gaps.
- Rural population per Taluka via WorldPop zonal sum, 76/76 Talukas populated.

### 8. Master Parquet
- Unified 44-year dekadal panel: 120,384 rows × 30 columns, 5.10 MB.
- Anti-leakage verified: all pre-2015 rows correctly null for SAR columns.

### 9. Offline PMTiles Basemap
- Maharashtra/Marathwada vector basemap, 18MB, zoom 0–10, includes Devanagari font support for bilingual (English/Marathi) UI needs.

### 10. OSRM Real Highway Road Matrix
- 456 reservoir-to-Taluka driving distances (6 reservoirs × 76 Talukas), 100% success rate.
- Distance range 2.25–406.03 km, mean 167.4 km — sanity-checked against real Marathwada geography.

## Known limitations / flags for team
- Aug 2015 SAR imagery does not exist (satellite launch timing) — demo materials referencing this date should use 2016-10-d2 instead.
- `taluka_static_metadata.csv` should replace any manual placeholder used by the MILP/OR-Tools pipeline.
- Large combined CSVs (CHIRPS, ERA5) are excluded from git (regenerable via merge scripts) due to GitHub's 100MB file limit.

## How to regenerate data locally
All raw/combined datasets are reproducible via the numbered scripts in `scripts/` (01 through 26), run in order. See script headers for GEE authentication requirements (`ee.Initialize(project='arnab1-515615')`).

---

## Pillar 2B Scope Change (gMAM Instanton Module)

The Freidlin-Wentzell gMAM instanton method (`omega_lab/03_casadi_gmam_instantons.py`, wrapped by `rust_core/kairos_physics/src/instanton.rs`) was **tested and ruled out** as an early-warning tool. It does **not** provide 4–6 dekad early warning for drought collapse: the quasi-potential barrier `V_j` coincides with or lags the `SMA_z` collapse threshold signal (confirmed by direct IPOPT bypass testing on `MH_LAT_06` and `MH_BID_03`, 2015).

Pillar 2B is strictly a **retrospective collapse-severity and attribution tool**, not a predictive or early-warning component.

- **Flagship retrospective figure:** `latur_beed_retrospective_severity_attribution.svg` (2015 vs 2013, `d10..d30`). The `d16` year-over-year barrier contrast (2015 is 79.4%–88.8% lower than 2013 across Beed and Latur) is **`n=1`, unvalidated**, and recorded strictly as a candidate follow-up direction — not a finished result.
- **Runtime & packaging:** See `PACKAGING.md`. `solve_gmam_instanton` is an on-demand offline call and is **not** self-contained in the `kairos_physics` wheel or part of the `< 35 ms` hot path.
- **Default solver behavior:** The `ALREADY_COLLAPSED` shortcut remains fixed as production default (no bypass exposed).
