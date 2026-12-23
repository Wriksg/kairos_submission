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

## Final Production Architecture & Tested-and-Rejected Results

Three separate enhancement attempts were rigorously tested against held-out validation and **failed to clear the improvement bar**. All three are documented plainly below rather than quietly dropped:

1. **Pillar 2B — gMAM Instanton Early Warning (TESTED & RULED OUT):**
   The Freidlin-Wentzell gMAM instanton method (`omega_lab/03_casadi_gmam_instantons.py`, wrapped by `rust_core/kairos_physics/src/instanton.rs`) does **not** provide 4–6 dekad early warning for drought collapse: `V_j` coincides with or lags the `SMA_z` collapse threshold signal (confirmed via direct IPOPT bypass test on `MH_LAT_06` and `MH_BID_03`, 2015). Re-scoped strictly as a **retrospective collapse-severity and attribution tool**. The `d16` year-over-year barrier contrast in `latur_beed_retrospective_severity_attribution.svg` (2015 is 79.4%–88.8% lower than 2013 across Beed and Latur) is **`n=1`, unvalidated** — a candidate follow-up direction only, not a finished result. `ALREADY_COLLAPSED` shortcut stays active as default (no bypass exposed).
2. **Stage 2 — Rust Rough Path Levy-Area ML Features (TESTED & REJECTED):**
   Adding the 6 `compute_rough_path_features_batch` columns to Stage 1 `mq_vec_d3` (`2014–2016` val) yielded noise-level `dSS` (`+0.0011 / +0.0036 / +0.0005`), flat-to-worse pinball (`-0.0001 / +0.0022 / -0.0000`), and wider ACI 90% intervals (`+0.0580 / +0.0182 / +0.0183`). Retained in the Rust physics core (`rough_paths.rs`, Pillars 1/3/4) for its original purpose, **excluded** from the ML feature set. See `ml/artifacts/stage2_rough_paths/REJECTED_NOTE.md`.
3. **Stage 3 — Physics-Residual / STLSQ Symbolic ML Feature (TESTED & REJECTED):**
   Integrating the calibrated 2-layer Brooks-Corey + 8-term STLSQ symbolic law (`discovered_symbolic_law.json`) with causal `1981–2013` climatological forcing into Stage 1 `mq_vec_d3` (`2014–2016` val) gave `dSS = -0.0026 / -0.0037 / +0.0002` and widened `flash_20d` ACI width (`+0.1537`), while standalone climatology-forced `y_phys_{t+2}` trailed Persistence (`SS = -0.2689`). Informative as a physics discovery (closing 86%–99% of monsoon bias under observed forcing), **excluded** from the ML feature set. See `ml/artifacts/stage3_physics_residual/REJECTED_NOTE.md`.
   - *Single-seed caveat (Stage 2 & Stage 3):* Comparisons were single training runs (`random_state=42`, `subsample=0.7`, `colsample_bytree=0.7`; `stage3` JSON omits `random_state`) with no multi-seed variance check. Small skill-score deltas (`+0.0002` to `+0.0036`, `-0.0026` / `-0.0037`) fall within plausible single-seed / subsampling noise and should not be read as exact differences. This reinforces the rejection decisions alongside Stage 3's `+0.1537` ACI width regression on `flash_20d`.

### Final Layer Summary
- **Rust Physics / Geometry Core (`rust_core/kairos_physics/`):** Pillars 1 (Rough Paths), 3 (Persistent Homology + Sheaf Dirichlet Energy), 4 (Fisher-Rao velocity + Wasserstein DRO), hydro-climatology fitters, closed-loop ACI, and 500-member Monte Carlo soil-water simulator — all retained in-core.
- **Pillar 2A (Offline Physics & Symbolic Discovery):** `data/physics/taluka_soil_params_76_real.json` and `data/physics/discovered_symbolic_law.json` — informative retrospective physics discovery, **not** used as ML features.
- **Pillar 2B (Offline Retrospective Attribution):** `solve_gmam_instanton` Rust->Python JSON call-out — retrospective severity/attribution only, **not** predictive, **not** on the `< 35 ms` hot path (see `PACKAGING.md`).
- **Production ML Layer (Stage 1 Baseline Only):** `ml/artifacts/stage1_v31_real/` — XGBoost `3.4.1` multi-quantile vector regressor (`mq_vec_d3`, `xgb_mq.ubj`), 33 bug-fixed real-data features (31 for `flash_20d`), `0.00%` raw quantile crossings across all horizons, closed-loop Rust ACI (`aci_state.json`), leak-proof splits (`ml/config.py`: `MAX_TARGET_YEAR = 2016`). Stage 2 & Stage 3 artifacts/scripts are retained strictly for reference, marked rejected.

### Locked One-Shot Blind Test Results (`2017 <= target_year <= 2023`, Commit `c58c0be`)
Evaluated **once** on the frozen Stage 1 `mq_vec_d3` models (`ml/07_blind_test_2017_2023.py` → `ml/artifacts/stage1_v31_real/metrics_test_2017_2023.json`). `ml/config.py` (`MAX_TARGET_YEAR = 2016`) remained intact; ACI warmed up causally from `2014–2016` (`|d_alpha| = 0.00e+00`, `|d_q_hat| = 0.00e+00` seam error); **`0` quantile crossings** across all `57,456` test predictions (`19,152 × 3`). No re-run, re-seed, or retune.

| Horizon | Val SS (`14–16`) | Blind SS (`17–23`) | RMSE (Pers) | PB | CRPS (`7q`) | DM Stat / `p`-value | Monsoon SS (`d16–d27`) | Non-Monsoon SS | Raw Cov90 (W) | Frozen CQR (W) | Online ACI (W, ratio) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`flash_20d`** | `+0.1665` | **`+0.1303`** | `0.8399` (`0.9658`) | `0.1777` | `0.3972` | **`-2.315` / `p = 0.0206`** | `+0.2352` | `+0.0335` | `81.52%` (`1.852`) | `94.98%` (`3.100`) | **`89.17%`** (`2.447`, `1.32×`) |
| **`seasonal_1m`** | `+0.1631` | `+0.0561` | `0.7574` (`0.8024`) | `0.1895` | `0.4236` | `-0.887` / `p = 0.3753` | `+0.1670` | `-0.0369` | `71.13%` (`1.897`) | `94.06%` (`3.147`) | **`88.60%`** (`2.763`, `1.46×`) |
| **`seasonal_3m`** | `+0.3290` | `+0.0023` | `1.2813` (`1.2843`) | `0.3093` | `0.7246` | `-0.027` / `p = 0.9787` | `+0.1666` | `-0.1019` | `74.64%` (`3.287`) | `91.67%` (`4.354`) | **`88.09%`** (`4.115`, `1.25×`) |

*(Diebold–Mariano test on `T = 252` dekadal-mean MSE differentials `KAIROS − Persistence`, Newey–West Bartlett lag `h−1 = 1 / 2 / 8`; negative `DM` = KAIROS lower MSE.)*

**Scoped Claims (What These Results Support vs. Do Not Support):**
- **Supported — `flash_20d` short-horizon skill:** Statistically significant out-of-time improvement over Persistence (`SS = +0.1303`, `p = 0.0206`; monsoon `SS = +0.2352`), with `0.00%` quantile crossing.
- **Supported — Online ACI calibration recovery:** Through the `2020` drought-to-wet regime shift (when raw coverage dropped to `49.49%` on `seasonal_1m` and `42.00%` on `seasonal_3m`, and SS fell to `-0.7831` / `-1.3623`), closed-loop online ACI restored overall coverage to **`88.09%–89.17%`** (settling to `89.58%–91.15%` in `2021–2022`), beating frozen validation CQR on both target accuracy and interval width across all three horizons.
- **Not supported — year-round superiority at 1–3 months:** `seasonal_1m` (`p = 0.3753`) and `seasonal_3m` (`p = 0.9787`) are **not** statistically significant vs. Persistence year-round. Treat them strictly as **monsoon-skilled seasonal outlooks** (`SS = +0.1670 / +0.1666` during `d16–d27`; positive in `2017–2018` droughts at `+0.241 / +0.147` and `+0.298 / +0.203`) whose year-round skill degrades in non-monsoon months and under sharp unseen regime shifts like `2020`.
