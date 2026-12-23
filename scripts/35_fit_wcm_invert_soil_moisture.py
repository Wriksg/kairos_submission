"""
KAIROS-GEO-Omega — Pillar 1 (Final assembly)
Script: 35_fit_wcm_invert_soil_moisture.py

FINAL VERSION (Dec 2026) — fixes the real bug, not a bounds tweak.

DIAGNOSIS (confirmed from actual run output):
  6/8 districts showed corr(A,B) = -1.00 exactly, all 8 districts hit
  a bound. That is not "hard to separate" -- it is mathematically
  degenerate. When B is small, tau2 = exp(-2BV/cosT) ~= 1 - 2BV/cosT,
  so veg = A*V*cosT*(1-tau2) ~= 2*A*B*V^2. A and B appear ONLY as the
  product A*B in this regime -- the optimizer can pick any A and
  compensate with B=k/A, which is exactly a -1.00 correlation and
  exactly why every district rammed into a bound. No bound or prior
  choice fixes this; the model has one fewer identifiable parameter
  than it has free parameters, given this data's RVI range.

FIX: remove the redundant degree of freedom structurally.
  1. Fit (A, B) ONCE, globally, pooling all districts' 2015-2016
     calibration rows. Canopy scattering structure (crop type/height)
     is reasonably shared across Marathwada cropland, so one global
     canopy fit is physically defensible and removes the degeneracy.
  2. Fix that global (A, B).
  3. Re-fit (C, D) PER DISTRICT with A,B held constant. This is now a
     well-posed 2-parameter fit per district. C/D genuinely should
     vary by district (soil texture/mineralogy differs geologically),
     so this is where the per-district signal belongs anyway.
  4. Report correlation between C and D only (2x2, not 4x4) -- this
     should now be far from +-1 for a sane fit.

CONFIDENCE-WEIGHTED UNCERTAINTY (added Dec 2026):
  Widening the (C,D) bounds (confirmed via re-run) did NOT meaningfully
  move most districts off their bounds or improve R2 -- this is
  structural (C,D) collinearity given ~100-300 calibration rows per
  district, not an artificial cap. All 8 districts remain flagged
  LOW CONFIDENCE. Since this can't be fixed by re-fitting, sigma_sar
  must honestly reflect it: previously sigma_sar was raw RMSE alone,
  which does NOT track how much variance the model actually explains
  (RMSE is an absolute error scale; R2 is relative to total variance,
  so two districts can share similar RMSE with very different R2).
  Fix: inflate sigma_sar by 1/sqrt(R2) (floored) so Wrik's EnKF sees
  honestly wider uncertainty for the weakest fits (e.g. Chhatrapati
  Sambhajinagar, R2=0.19) than the strongest (e.g. Latur, R2=0.65),
  instead of a near-flat sigma_sar band that doesn't track confidence.

Everything else (anti-leakage structure, zero-disruption I/O
contract, column names, output path, QA bounds) is unchanged from
the original script.
"""

import pandas as pd
import numpy as np
import glob
import os
from scipy.optimize import curve_fit

WCM_RAW_DIR = "data/raw/sentinel1_wcm"
LAYER1_RAW_DIR = "data/raw/era5_layer1_calib"
PARQUET_PATH = "data/processed/kairos_raw_dekadal.parquet"
OUT_DIR = "data/processed/geo_omega"
OUT_PATH = os.path.join(OUT_DIR, "sar_wcm_soil_moisture_2015_2024.parquet")

FIT_START_YEAR = 2015
FIT_END_YEAR = 2016  # inclusive — anti-leakage boundary, do not change
THETA_REF_DEG = 38.0
RAIN_FILTER_PERCENTILE = 75

SM_MIN, SM_MAX = 0.02, 0.55
HIGH_CORR_THRESHOLD = 0.9
MIN_ROWS_PER_DISTRICT = 30
R2_FLOOR = 0.05  # avoid divide-by-near-zero for degenerate fits when inflating sigma_sar

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Load and merge SAR WCM CSVs (2015-2024)
# ---------------------------------------------------------
wcm_files = sorted(glob.glob(os.path.join(WCM_RAW_DIR, "*.csv")))
print(f"Found {len(wcm_files)} Sentinel-1 WCM CSV files.")
EXPECTED_WCM_FILES = 2024 - 2015 + 1
assert len(wcm_files) == EXPECTED_WCM_FILES, (
    f"Expected {EXPECTED_WCM_FILES} files, found {len(wcm_files)}"
)
sar = pd.concat([pd.read_csv(f) for f in wcm_files], ignore_index=True)
print(f"SAR combined shape: {sar.shape}")

# ---------------------------------------------------------
# 2. Load and merge layer_1 calibration CSVs (2015-2016 only)
# ---------------------------------------------------------
layer1_files = sorted(glob.glob(os.path.join(LAYER1_RAW_DIR, "*.csv")))
print(f"Found {len(layer1_files)} ERA5 layer_1 calibration CSV files.")
EXPECTED_LAYER1_FILES = FIT_END_YEAR - FIT_START_YEAR + 1
assert len(layer1_files) == EXPECTED_LAYER1_FILES, (
    f"Expected {EXPECTED_LAYER1_FILES} files, found {len(layer1_files)}"
)
layer1 = pd.concat([pd.read_csv(f) for f in layer1_files], ignore_index=True)

if "mean" in layer1.columns and "sm_layer1_m3m3" not in layer1.columns:
    layer1 = layer1.rename(columns={"mean": "sm_layer1_m3m3"})
    print("Renamed column 'mean' -> 'sm_layer1_m3m3'")

# ---------------------------------------------------------
# 3. Join rain_mm from EXISTING parquet (read-only)
# ---------------------------------------------------------
raw = pd.read_parquet(
    PARQUET_PATH, columns=["taluka_id", "year", "month", "dekad", "rain_mm"]
)
sar = sar.merge(raw, on=["taluka_id", "year", "month", "dekad"], how="left")
print(f"SAR + rain merged shape: {sar.shape}")

# ---------------------------------------------------------
# 4. Incidence-angle normalization
# ---------------------------------------------------------
theta_ref_rad = np.radians(THETA_REF_DEG)
cos_ref = np.cos(theta_ref_rad)
cos_ref_sq = cos_ref ** 2
theta_i_rad = np.radians(sar["sar_incidence_angle_deg"])
cos_i_sq = np.cos(theta_i_rad) ** 2
sar["gamma0_vv"] = sar["sar_vv_lin"] * (cos_ref_sq / cos_i_sq)

# ---------------------------------------------------------
# 5. Build calibration subset: 2015-2016, rain-filtered, joined to layer1
# ---------------------------------------------------------
print(f"\n--- Anti-Leakage Check: fitting on {FIT_START_YEAR}-{FIT_END_YEAR} only ---")
cal = sar[(sar["year"] >= FIT_START_YEAR) & (sar["year"] <= FIT_END_YEAR)].copy()
cal = cal.merge(layer1[["taluka_id", "year", "month", "dekad", "sm_layer1_m3m3"]],
                on=["taluka_id", "year", "month", "dekad"], how="left")

rain_threshold = cal["rain_mm"].quantile(RAIN_FILTER_PERCENTILE / 100)
cal_stable = cal[cal["rain_mm"] <= rain_threshold].dropna(
    subset=["gamma0_vv", "sar_rvi_cropland", "sm_layer1_m3m3", "district_name"]
)
print(f"Calibration subset: {len(cal_stable)} rows across "
      f"{cal_stable['district_name'].nunique()} districts")
assert cal_stable["year"].max() <= FIT_END_YEAR, "LEAKAGE: post-2016 data in calibration subset!"

# ===========================================================
# STEP A — Fit global canopy parameters (A, B), pooling ALL districts
# ===========================================================
print("\n--- Step A: fitting GLOBAL canopy parameters (A, B) across all districts ---")

def veg_only_model(V, A, B):
    tau2 = np.exp(-2 * B * V / cos_ref)
    return A * V * cos_ref * (1 - tau2)

V_all = cal_stable["sar_rvi_cropland"].values
theta1_all = cal_stable["sm_layer1_m3m3"].values
y_all = cal_stable["gamma0_vv"].values

def wcm_model(X, A, B, C, D):
    V, theta1 = X
    tau2 = np.exp(-2 * B * V / cos_ref)
    veg = A * V * cos_ref * (1 - tau2)
    soil_db = C + D * theta1
    soil_lin = np.power(10.0, soil_db / 10.0)
    return veg + tau2 * soil_lin

p0_global = [0.1, 0.5, -12.0, 20.0]
bounds_global = ([0.0, 0.01, -20.0, 10.0], [1.0, 5.0, -5.0, 30.0])

popt_global, pcov_global = curve_fit(
    wcm_model, (V_all, theta1_all), y_all,
    p0=p0_global, bounds=bounds_global, maxfev=20000
)
A_GLOBAL, B_GLOBAL, C_global_unused, D_global_unused = popt_global
perr_global = np.sqrt(np.diag(pcov_global))
corr_global = pcov_global / np.outer(perr_global, perr_global)
print(f"Global fit: A={A_GLOBAL:.4f} B={B_GLOBAL:.4f} "
      f"(pooled n={len(cal_stable)}, corr(A,B)={corr_global[0,1]:.2f})")
if abs(corr_global[0, 1]) > HIGH_CORR_THRESHOLD:
    print("  WARNING: even the pooled A,B fit is highly correlated. "
          "RVI range may be too narrow across the whole dataset, not just "
          "per-district. Treat A_GLOBAL/B_GLOBAL as a fixed modeling choice, "
          "not a precisely known physical constant.")

print(f"\nFixing A={A_GLOBAL:.4f}, B={B_GLOBAL:.4f} for all districts going forward.")

# ===========================================================
# STEP B — Fit (C, D) PER DISTRICT with A, B held fixed
# ===========================================================
print("\n--- Step B: fitting per-district soil parameters (C, D), A/B fixed ---")

def wcm_model_soil_only(theta1, C, D, V, A, B):
    tau2 = np.exp(-2 * B * V / cos_ref)
    veg = A * V * cos_ref * (1 - tau2)
    soil_db = C + D * theta1
    soil_lin = np.power(10.0, soil_db / 10.0)
    return veg + tau2 * soil_lin

district_params = {}
district_fit_quality = {}

for district, grp in cal_stable.groupby("district_name"):
    if len(grp) < MIN_ROWS_PER_DISTRICT:
        print(f"  SKIP {district}: only {len(grp)} rows (< {MIN_ROWS_PER_DISTRICT})")
        continue

    V = grp["sar_rvi_cropland"].values
    theta1 = grp["sm_layer1_m3m3"].values
    y_obs = grp["gamma0_vv"].values

    p0_cd = [-15.0, 20.0]
    bounds_cd = ([-30.0, 5.0], [-5.0, 60.0])

    def model_fixed_ab(theta1_in, C, D, V=V, A=A_GLOBAL, B=B_GLOBAL):
        return wcm_model_soil_only(theta1_in, C, D, V, A, B)

    try:
        popt, pcov = curve_fit(
            model_fixed_ab, theta1, y_obs, p0=p0_cd, bounds=bounds_cd, maxfev=20000
        )
        C, D = popt
        y_pred = model_fixed_ab(theta1, C, D)
        residuals = y_obs - y_pred
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y_obs - np.mean(y_obs)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan

        perr = np.sqrt(np.diag(pcov))
        corr_cd = pcov[0, 1] / (perr[0] * perr[1]) if np.all(perr > 0) else np.nan
        low_confidence = np.isfinite(corr_cd) and abs(corr_cd) > HIGH_CORR_THRESHOLD
        at_bound = any(
            abs(val - lo) < 0.01 * max(abs(lo), 1e-6) or
            abs(val - hi) < 0.01 * max(abs(hi), 1e-6)
            for val, lo, hi in zip(popt, bounds_cd[0], bounds_cd[1])
        )

        district_params[district] = {"A": A_GLOBAL, "B": B_GLOBAL, "C": C, "D": D}
        district_fit_quality[district] = {
            "rmse": rmse, "r2": r2, "n": len(grp),
            "low_confidence": low_confidence, "corr_cd": corr_cd, "at_bound": at_bound,
        }
        flag = ""
        if low_confidence:
            flag += f" [LOW CONFIDENCE: corr(C,D)={corr_cd:.2f}]"
        if at_bound:
            flag += " [AT BOUND]"
        print(f"  {district}: C={C:.4f} D={D:.4f} | R2={r2:.3f} RMSE={rmse:.5f} n={len(grp)}{flag}")
    except Exception as e:
        print(f"  FAILED {district}: {e}")

assert len(district_params) > 0, "No districts successfully fit — cannot proceed."

n_low_conf = sum(1 for q in district_fit_quality.values() if q["low_confidence"])
print(f"\n{n_low_conf}/{len(district_fit_quality)} districts flagged LOW CONFIDENCE.")

# ===========================================================
# STEP C — Closed-form inversion for theta_SAR across FULL 2015-2024
# ===========================================================
print(f"\n--- Inverting theta_SAR across {sar['year'].min()}-{sar['year'].max()} ---")

def invert_row(row, params):
    V = row["sar_rvi_cropland"]
    gamma_vv = row["gamma0_vv"]
    if pd.isna(V) or pd.isna(gamma_vv):
        return np.nan
    A, B, C, D = params["A"], params["B"], params["C"], params["D"]
    tau2 = np.exp(-2 * B * V / cos_ref)
    veg = A * V * cos_ref * (1 - tau2)
    if tau2 <= 1e-8:
        return np.nan
    soil_lin = (gamma_vv - veg) / tau2
    soil_lin = max(soil_lin, 1e-6)
    return (10 * np.log10(soil_lin) - C) / D

print("\n--- sigma_sar confidence weighting (R2-inflated) ---")
results = []
for district, grp in sar.groupby("district_name"):
    if district not in district_params:
        continue
    params = district_params[district]
    quality = district_fit_quality[district]
    grp = grp.copy()
    grp["sar_sm_inv_raw"] = grp.apply(lambda r: invert_row(r, params), axis=1)

    # Inflate sigma_sar by 1/sqrt(R2) so low-R2 (weakly explained) district
    # fits get honestly wider uncertainty than high-R2 fits, instead of
    # raw RMSE alone which doesn't track how much variance was explained.
    r2_val = quality["r2"]
    confidence_inflation = 1.0 / np.sqrt(max(r2_val, R2_FLOOR))
    sigma_sar_val = quality["rmse"] * confidence_inflation

    grp["sigma_sar"] = sigma_sar_val
    grp["low_confidence_fit"] = quality["low_confidence"]
    results.append(grp)

    print(f"  {district}: R2={r2_val:.3f} RMSE={quality['rmse']:.5f} "
          f"-> sigma_sar={sigma_sar_val:.5f} (inflation x{confidence_inflation:.2f})")

inverted = pd.concat(results, ignore_index=True)
print(f"\nInverted rows: {len(inverted)} / {len(sar)} "
      f"({100*len(inverted)/len(sar):.2f}%)")

n_null_raw = inverted["sar_sm_inv_raw"].isna().sum()
print(f"Null sar_sm_inv_raw: {n_null_raw} ({100*n_null_raw/len(inverted):.2f}%)")

# ===========================================================
# STEP D — Physical bounds QA (clip + flag)
# ===========================================================
print("\n--- Physical Bounds QA ---")
raw_valid = inverted["sar_sm_inv_raw"].dropna()
print(f"Raw inverted range before clip: [{raw_valid.min():.4f}, {raw_valid.max():.4f}]")
out_of_bounds = ((inverted["sar_sm_inv_raw"] < SM_MIN) | (inverted["sar_sm_inv_raw"] > SM_MAX)).sum()
print(f"Rows outside [{SM_MIN},{SM_MAX}] before clip: {out_of_bounds} "
      f"({100*out_of_bounds/len(inverted):.2f}%)")

inverted["sar_sm_inv_outlier_flag"] = (
    (inverted["sar_sm_inv_raw"] < SM_MIN) | (inverted["sar_sm_inv_raw"] > SM_MAX)
)
inverted["sar_sm_inv"] = inverted["sar_sm_inv_raw"].clip(SM_MIN, SM_MAX)

final_valid = inverted["sar_sm_inv"].dropna()
print(f"Final sar_sm_inv range after clip: [{final_valid.min():.4f}, {final_valid.max():.4f}]")
assert final_valid.min() >= SM_MIN and final_valid.max() <= SM_MAX, "Bounds QA failed after clip!"

n_low_conf_rows = inverted["low_confidence_fit"].sum()
print(f"Rows from LOW CONFIDENCE district fits: {n_low_conf_rows} "
      f"({100*n_low_conf_rows/len(inverted):.2f}% of output)")

# ===========================================================
# STEP E — Final anti-leakage assertion
# ===========================================================
assert cal_stable["year"].between(FIT_START_YEAR, FIT_END_YEAR).all(), \
    "LEAKAGE CHECK FAILED."
print(f"\nPASSED: WCM constants fit only on {FIT_START_YEAR}-{FIT_END_YEAR}, "
      f"applied forward across {inverted['year'].min()}-{inverted['year'].max()}.")

# ===========================================================
# STEP F — Select final columns and save
# ===========================================================
final_cols = [
    "taluka_id", "year", "month", "dekad",
    "sar_sm_inv", "sigma_sar", "sar_sm_inv_outlier_flag", "low_confidence_fit",
]
out_df = inverted[final_cols].copy()
out_df.to_parquet(OUT_PATH, index=False)
print(f"\nSaved: {OUT_PATH}")
print(f"Final shape: {out_df.shape}")
print(out_df.describe())

print("\n--- Per-district fit quality summary ---")
print(f"Global canopy params: A={A_GLOBAL:.4f} B={B_GLOBAL:.4f}")
for district, q in district_fit_quality.items():
    flag = " [LOW CONFIDENCE]" if q["low_confidence"] else ""
    print(f"  {district}: R2={q['r2']:.3f} RMSE={q['rmse']:.5f} n={q['n']}{flag}")