"""Stage 3: Stage 1 mq_vec_d3 (33 real features) + calibrated 2-layer physics & STLSQ symbolic law.

Strictly reads year <= MAX_TARGET_YEAR (2016). Zero 2017+ rows loaded.
NO Rough Path Levy-area features (rejected after Stage 2).
Exact drift parity with omega_lab/03_casadi_gmam_instantons.py lines 25-93.
Causal future forcing for rollout: frozen 1981-2013 dekadal climatology (zero future weather leakage).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import kairos_physics
from sklearn.metrics import mean_squared_error

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURE_PATH,
    MAX_TARGET_YEAR,
    MIN_FEATURE_YEAR,
    QUANTILES,
    RAW_PATH,
    TRAIN_MAX_YEAR,
    VAL_MIN_YEAR,
)

CLIP_Z = 3.719016
Z1, Z2, DZ_M, THETA_S, T_REF = 70.0, 210.0, 0.14, 0.55, 25.0
N_SUB = 4
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76
STAGE3_DIR = "ml/artifacts/stage3_physics_residual"
STAGE1_DIR = "ml/artifacts/stage1_v31_real"


def np_softplus(z, eps=1e-2):
    return 0.5 * (z + np.sqrt(z * z + eps * eps))


def np_soft_clamp(x, lo, hi, frac=0.05):
    eps = max(frac * (hi - lo), 1e-4)
    x_lo = lo + np_softplus(x - lo, eps)
    return hi - np_softplus(hi - x_lo, eps)


def np_brooks_corey_k(th, k_s, b):
    se = np_soft_clamp(th / THETA_S, 0.02, 0.99, frac=0.02)
    return k_s * np.power(se, 2.0 * b + 3.0)


def np_es(t_c):
    return 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))


def drift_step_vec(th1, th2, p_vecs, rain_t, pet_t, t_t, vpd_t, vci_01, law):
    theta_wp, theta_fc, k_s, b, lam, k_et = p_vecs
    inv_fc_wp = 1.0 / np.maximum(theta_fc - theta_wp, 0.05)
    pet_base = k_et * pet_t

    st = law["stlsq_best"]
    sc = law["soft_clamp_spec"]
    ib = sc["input_bounds_2002_2013"]
    ob = sc["output_bounds_p005_p995"]
    intercept = float(st["intercept_raw"])
    coefs = st["coef_raw"]

    f_es = np_soft_clamp((th1 - theta_wp) * inv_fc_wp, 0.0, 1.0, frac=0.05)
    f_tr = np_soft_clamp((th2 - theta_wp) * inv_fc_wp, 0.0, 1.0, frac=0.05)
    f_vci = 0.30 + 0.70 * vci_01

    ef_est = np_soft_clamp(0.35 * f_es + 0.65 * f_tr * f_vci, 0.0, 1.0, frac=0.05)
    vpd_eff = vpd_t + lam * (1.0 - ef_est) * np_softplus(t_t - T_REF, 0.25)
    pet_eff = pet_base * (1.0 + 0.12 * np_softplus(vpd_eff - vpd_t, 0.05) / (vpd_t + 0.5))

    e_s = 0.35 * pet_eff * f_es
    t_r = 0.65 * pet_eff * f_tr * f_vci
    k1 = np_brooks_corey_k(th1, k_s, b)
    k2 = np_brooks_corey_k(th2, k_s, b)
    q12 = 0.5 * (k1 + k2) * ((th1 - th2) / DZ_M + 1.0)

    b1 = (rain_t - e_s - q12) / Z1
    b2 = (q12 - t_r - k2) / Z2

    th_c = np_soft_clamp(0.25 * th1 + 0.75 * th2, ib["theta"][0], ib["theta"][1], frac=0.05)
    vpd_c = np_soft_clamp(vpd_t, ib["vpd"][0], ib["vpd"][1], frac=0.05)
    vci_c = np_soft_clamp(vci_01, ib["vci"][0], ib["vci"][1], frac=0.05)
    rn_c = np_soft_clamp(rain_t / 100.0, ib["rain_norm"][0], ib["rain_norm"][1], frac=0.05)
    one_m_ef = 1.0 - ef_est

    r_raw = (
        intercept
        + coefs.get("theta", 0.0) * th_c
        + coefs.get("vpd", 0.0) * vpd_c
        + coefs.get("vci", 0.0) * vci_c
        + coefs.get("theta_pow_neg_b", 0.0) * np.power(np_soft_clamp(th_c, 0.05, 0.60, frac=0.05), -b)
        + coefs.get("vpd_x_1m_ef", 0.0) * vpd_c * one_m_ef
        + coefs.get("theta_x_vpd", 0.0) * th_c * vpd_c
        + coefs.get("rain_norm", 0.0) * rn_c
    )
    r_safe = np_soft_clamp(r_raw, ob[0], ob[1], frac=0.05)
    return b1 + 0.25 * r_safe, b2 + 0.75 * r_safe


def rollout_causal_phys(df_in, params_all, law, clim_forcing, sm_stats_lookup, max_h=9):
    """Vectorized causal rollout from sm_rz(t) using frozen 1981-2013 climatological forcing."""
    tids = df_in["taluka_id"].to_numpy()
    deks = df_in["dekad_of_year"].to_numpy(dtype=int)
    sm0 = df_in["sm_rz_m3m3"].to_numpy(dtype=np.float64)
    vci01 = np.clip(df_in["vci_for_phys"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)

    n = len(df_in)
    p_wp = np.array([params_all[t]["theta_wp"] for t in tids])
    p_fc = np.array([params_all[t]["theta_fc"] for t in tids])
    p_ks = np.array([params_all[t]["K_s"] for t in tids])
    p_b = np.array([params_all[t]["b"] for t in tids])
    p_lam = np.array([params_all[t]["lambda_vpd"] for t in tids])
    p_ket = np.array([params_all[t]["k_et"] for t in tids])
    p_vecs = (p_wp, p_fc, p_ks, p_b, p_lam, p_ket)

    # Index lookup table (76 talukas x 36 dekads) for fast vectorized forcing access
    tid_list = sorted(params_all.keys())
    tid_to_i = {t: i for i, t in enumerate(tid_list)}
    t_idx = np.array([tid_to_i[t] for t in tids], dtype=int)

    rain_tbl = np.zeros((len(tid_list), 36))
    pet_tbl = np.zeros((len(tid_list), 36))
    tmean_tbl = np.zeros((len(tid_list), 36))
    vpd_tbl = np.zeros((len(tid_list), 36))
    sm_mu_tbl = np.zeros((len(tid_list), 36))
    sm_sg_tbl = np.ones((len(tid_list), 36))
    for i, t in enumerate(tid_list):
        for d in range(1, 37):
            cf = clim_forcing[t][f"d{d}"]
            rain_tbl[i, d - 1] = cf["rain_mm"]
            pet_tbl[i, d - 1] = cf["pet_mm"]
            tmean_tbl[i, d - 1] = cf["tmean_c"]
            vpd_tbl[i, d - 1] = cf["vpd"]
            ss = sm_stats_lookup[t]["stats"][f"d{d}"]
            sm_mu_tbl[i, d - 1] = ss["sm_mu"]
            sm_sg_tbl[i, d - 1] = ss["sm_sigma"]

    th1, th2 = sm0.copy(), sm0.copy()
    dt = 1.0 / N_SUB
    out_sma = {}
    out_sm = {}
    for step in range(1, max_h + 1):
        dk0 = (deks - 1 + step) % 36  # 0-based dekad index at t + step
        rn = rain_tbl[t_idx, dk0]
        pt = pet_tbl[t_idx, dk0]
        tm = tmean_tbl[t_idx, dk0]
        vp = vpd_tbl[t_idx, dk0]
        for _ in range(N_SUB):
            b1, b2 = drift_step_vec(th1, th2, p_vecs, rn, pt, tm, vp, vci01, law)
            th1 = np.clip(th1 + dt * b1, 0.05, THETA_S)
            th2 = np.clip(th2 + dt * b2, 0.05, THETA_S)
        if step in (2, 3, 9):
            sm_rz_hat = 0.25 * th1 + 0.75 * th2
            sma_hat = np.clip((sm_rz_hat - sm_mu_tbl[t_idx, dk0]) / sm_sg_tbl[t_idx, dk0], -CLIP_Z, CLIP_Z)
            out_sm[step] = sm_rz_hat
            out_sma[step] = sma_hat
    return out_sma, out_sm


def pinball_loss(y_true, y_pred, alpha):
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def eval_split(y_true, y_pers, preds_raw):
    crossings = int((np.diff(preds_raw, axis=1) < 0).any(axis=1).sum())
    preds_s = np.sort(preds_raw, axis=1)
    y_med = preds_s[:, 3]
    pb = {f"q{int(q*100):02d}": pinball_loss(y_true, preds_s[:, i], q) for i, q in enumerate(QUANTILES)}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_med)))
    rmse_p = float(np.sqrt(mean_squared_error(y_true, y_pers)))
    ss = float(1.0 - rmse / rmse_p) if rmse_p > 0 else float("nan")
    q05, q95 = preds_s[:, 0], preds_s[:, -1]
    return {
        "n_rows": int(len(y_true)),
        "rmse": rmse,
        "persistence_rmse": rmse_p,
        "skill_score": ss,
        "pinball_mean": float(np.mean(list(pb.values()))),
        "pinball_by_q": pb,
        "raw_cov90": float(np.mean((y_true >= q05) & (y_true <= q95))),
        "raw_width90": float(np.mean(q95 - q05)),
        "raw_crossings": crossings,
        "raw_crossing_pct": float(crossings / len(y_true)) if len(y_true) else 0.0,
    }


def calibrate_aci_from_preds(df_val, y_true, q05, q95):
    order = np.lexsort((df_val["taluka_id"].to_numpy(), df_val["dekad_of_year"].to_numpy(), df_val["year"].to_numpy()))
    df_s = df_val.iloc[order].reset_index(drop=True)
    y_s, q05_s, q95_s = y_true[order], q05[order], q95[order]
    e_signed = np.maximum(q05_s - y_s, y_s - q95_s)
    dekad_sizes = df_s.groupby(["year", "dekad_of_year"], sort=True).size().to_numpy().astype(int).tolist()
    alpha_d, qhat_d = kairos_physics.run_aci_dekadal_closed_loop(
        e_signed.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
    )
    qhat_row = np.repeat(np.asarray(qhat_d, dtype=np.float64), dekad_sizes)
    sw = q95_s - q05_s
    aw = (q95_s + qhat_row) - (q05_s - qhat_row)
    return {
        "n_dekads": int(len(dekad_sizes)),
        "n_obs": int(len(df_s)),
        "alpha_mean": float(np.mean(alpha_d)),
        "alpha_final": float(alpha_d[-1]),
        "q_hat_final": float(qhat_d[-1]),
        "calib_signed_e_q90_2014_2016": float(np.quantile(e_signed, 1.0 - TARGET_ALPHA)),
        "val_coverage": {"static": float(np.mean(e_signed <= 0.0)), "aci": float(np.mean(e_signed <= qhat_row))},
        "val_width90": {"static": float(np.mean(sw)), "aci": float(np.mean(aw)), "inflation_ratio": float(np.mean(aw) / np.mean(sw))},
    }


def main():
    os.makedirs(STAGE3_DIR, exist_ok=True)
    params_all = json.load(open("data/physics/taluka_soil_params_76_real.json", encoding="utf-8"))["talukas"]
    law = json.load(open("data/physics/discovered_symbolic_law.json", encoding="utf-8"))
    clim_sm = json.load(open("ml/artifacts/climatology_params_1981_2013.json", encoding="utf-8"))

    # Strict <= MAX_TARGET_YEAR (2016) Parquet pushdown — zero 2017+ rows read
    feat = pd.read_parquet(FEATURE_PATH, filters=[("year", ">=", MIN_FEATURE_YEAR), ("year", "<=", MAX_TARGET_YEAR)])
    raw = pd.read_parquet(
        RAW_PATH,
        columns=["taluka_id", "year", "dekad_of_year", "rain_mm", "pet_mm", "tmean_c", "td_c", "sm_rz_m3m3"],
        filters=[("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(feat["year"].max()) <= MAX_TARGET_YEAR
    assert int(raw["year"].max()) <= MAX_TARGET_YEAR

    raw["vpd"] = np.maximum(0.0, np_es(raw["tmean_c"].to_numpy()) - np_es(raw["td_c"].to_numpy()))

    # Frozen 1981-2013 climatological forcing (strictly causal, zero future-weather leakage)
    b81_13 = raw[(raw["year"] >= 1981) & (raw["year"] <= TRAIN_MAX_YEAR)]
    cf_df = b81_13.groupby(["taluka_id", "dekad_of_year"])[["rain_mm", "pet_mm", "tmean_c", "vpd"]].mean().reset_index()
    clim_forcing = {}
    for r in cf_df.itertuples(index=False):
        clim_forcing.setdefault(r.taluka_id, {})[f"d{int(r.dekad_of_year)}"] = {
            "rain_mm": float(r.rain_mm), "pet_mm": float(r.pet_mm),
            "tmean_c": float(r.tmean_c), "vpd": float(r.vpd),
        }
    with open(os.path.join(STAGE3_DIR, "clim_forcing_1981_2013.json"), "w", encoding="utf-8") as f:
        json.dump(clim_forcing, f)

    df = feat.merge(
        raw[["taluka_id", "year", "dekad_of_year", "sm_rz_m3m3"]],
        on=["taluka_id", "year", "dekad_of_year"],
        how="left",
    ).sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)

    # For physics rollout ONLY: fill the 31 cloud-blackout vci_t NaNs using frozen 2002-2013 dekadal median
    # (XGBoost continues to receive original vci_t with 31 native NaNs untouched!)
    vci_med_df = df[df["year"] <= TRAIN_MAX_YEAR].groupby(["taluka_id", "dekad_of_year"])["vci_t"].median().rename("vci_med_02_13")
    df = df.merge(vci_med_df, on=["taluka_id", "dekad_of_year"], how="left")
    df["vci_for_phys"] = df["vci_t"].fillna(df["vci_med_02_13"]).fillna(50.0)

    out_sma, _ = rollout_causal_phys(df, params_all, law, clim_forcing, clim_sm, max_h=9)
    df["phys_sma_t2"] = out_sma[2]
    df["phys_sma_t3"] = out_sma[3]
    df["phys_sma_t9"] = out_sma[9]

    # Causality assertion: <= 2013 standalone rollout is bit-identical to full <= 2016 slice
    df_13 = df[df["year"] <= TRAIN_MAX_YEAR].copy().reset_index(drop=True)
    out_sma_13, _ = rollout_causal_phys(df_13, params_all, law, clim_forcing, clim_sm, max_h=9)
    mask_13 = (df["year"] <= TRAIN_MAX_YEAR).to_numpy()
    for step in (2, 3, 9):
        assert np.allclose(out_sma[step][mask_13], out_sma_13[step], atol=0.0, rtol=0.0), f"CAUSALITY FAIL step={step}"
    print("Physics Rollout Causality Test (<=2013 standalone vs <=2016): PASS (bit-identical)")

    # Construct shifted targets & EXACT horizon-shift alignment assertions
    df["target_flash"] = df.groupby("taluka_id")["sma_t"].shift(-2)
    df["target_flash_year"] = df.groupby("taluka_id")["year"].shift(-2)
    df["target_flash_dek"] = df.groupby("taluka_id")["dekad_of_year"].shift(-2)
    df["target_seasonal_1m"] = df.groupby("taluka_id")["spei_3m"].shift(-3)
    df["target_seasonal_1m_year"] = df.groupby("taluka_id")["year"].shift(-3)
    df["target_seasonal_1m_dek"] = df.groupby("taluka_id")["dekad_of_year"].shift(-3)
    df["target_seasonal"] = df.groupby("taluka_id")["spei_3m"].shift(-9)
    df["target_seasonal_year"] = df.groupby("taluka_id")["year"].shift(-9)
    df["target_seasonal_dek"] = df.groupby("taluka_id")["dekad_of_year"].shift(-9)

    for lbl, h, dc in [("flash_20d", 2, "target_flash_dek"), ("seasonal_1m", 3, "target_seasonal_1m_dek"), ("seasonal_3m", 9, "target_seasonal_dek")]:
        m_ok = df[dc].notna()
        expected_dek = ((df.loc[m_ok, "dekad_of_year"].to_numpy(dtype=int) - 1 + h) % 36) + 1
        actual_dek = df.loc[m_ok, dc].to_numpy(dtype=int)
        assert np.array_equal(expected_dek, actual_dek), f"HORIZON ALIGNMENT FAIL on {lbl}!"
    print("Horizon-Shift Alignment Assert (d_{t+h} == (d_t+h) mod 36): PASS on 100% of rows for h=2,3,9")

    # Flash residual target: r = SMA_{t+2} - y_phys_{t+2}
    df["r_flash"] = df["target_flash"] - df["phys_sma_t2"]

    # Standalone physics rollout check on flash_20d (BEFORE XGBoost trains)
    print("\n=== STANDALONE CAUSAL PHYSICS ROLLOUT y_phys_{t+2} vs PERSISTENCE ===")
    fl_base = df.dropna(subset=["target_flash"])
    for sname, m in [
        ("TRAIN", (fl_base["year"] <= TRAIN_MAX_YEAR) & fl_base["target_flash_year"].notna() & (fl_base["target_flash_year"] <= TRAIN_MAX_YEAR)),
        ("VAL  ", (fl_base["year"] >= VAL_MIN_YEAR) & (fl_base["year"] <= MAX_TARGET_YEAR) & fl_base["target_flash_year"].notna() & (fl_base["target_flash_year"] <= MAX_TARGET_YEAR)),
    ]:
        yt = fl_base.loc[m, "target_flash"].to_numpy()
        yp = fl_base.loc[m, "phys_sma_t2"].to_numpy()
        yper = fl_base.loc[m, "sma_t"].to_numpy()
        rr = yt - yp
        rm_p = float(np.sqrt(mean_squared_error(yt, yp)))
        rm_per = float(np.sqrt(mean_squared_error(yt, yper)))
        print("  %s | n=%d | Phys RMSE=%.4f | Pers RMSE=%.4f | Phys SS=%+.4f | r_mean=%+.4f | r_std=%.4f" % (
            sname, int(m.sum()), rm_p, rm_per, 1.0 - rm_p / rm_per, float(rr.mean()), float(rr.std())
        ))

    # Build exact Stage 1 base feature list (33 real features, NO Rough Path)
    s1_base_cols = [c for c in feat.columns if c not in ["taluka_id", "year", "dekad_of_year"]]
    assert len(s1_base_cols) == 33, f"Expected 33 Stage 1 features, got {len(s1_base_cols)}"

    hp = dict(
        objective="reg:quantileerror", quantile_alpha=QUANTILES, tree_method="hist",
        n_estimators=500, learning_rate=0.03, max_depth=3, subsample=0.7,
        colsample_bytree=0.7, min_child_weight=50, reg_alpha=3.0, reg_lambda=25.0,
        random_state=42, n_jobs=-1, early_stopping_rounds=30,
    )

    configs = [
        ("flash_20d",   "target_flash",       "r_flash",            "target_flash_year",       "sma_t",   [c for c in s1_base_cols if c not in ["sma_t", "sm_deficit_x_vpd"]] + ["phys_sma_t2"], "phys_sma_t2", True),
        ("seasonal_1m", "target_seasonal_1m", "target_seasonal_1m", "target_seasonal_1m_year", "spei_3m", s1_base_cols + ["phys_sma_t3"], "phys_sma_t3", False),
        ("seasonal_3m", "target_seasonal",    "target_seasonal",    "target_seasonal_year",    "spei_3m", s1_base_cols + ["phys_sma_t9"], "phys_sma_t9", False),
    ]

    metrics = {"mode": "stage3_s1_plus_physics_mq_vec_d3", "max_target_year": MAX_TARGET_YEAR, "horizons": {}}
    aci_all = {}

    for hname, eval_col, fit_col, ty_col, pers_col, fcols, phys_col, is_residual in configs:
        sub = df.dropna(subset=[eval_col, fit_col]).copy()
        tr = sub[(sub["year"] <= TRAIN_MAX_YEAR) & sub[ty_col].notna() & (sub[ty_col] <= TRAIN_MAX_YEAR)].copy()
        va = sub[(sub["year"] >= VAL_MIN_YEAR) & (sub["year"] <= MAX_TARGET_YEAR) & sub[ty_col].notna() & (sub[ty_col] <= MAX_TARGET_YEAR)].copy()
        assert int(tr[ty_col].max()) <= TRAIN_MAX_YEAR and int(va[ty_col].max()) <= MAX_TARGET_YEAR

        print("\n--- Stage 3 [%s] | residual=%s | n_features=%d | Train=%d | Val=%d ---" % (hname, is_residual, len(fcols), len(tr), len(va)))
        model = xgb.XGBRegressor(**hp)
        model.fit(tr[fcols], tr[fit_col], eval_set=[(va[fcols], va[fit_col])], verbose=False)
        hdir = os.path.join(STAGE3_DIR, hname)
        os.makedirs(hdir, exist_ok=True)
        mpath = os.path.join(hdir, "xgb_mq.ubj")
        model.save_model(mpath)

        ptr_raw = model.predict(tr[fcols])
        pva_raw = model.predict(va[fcols])
        if is_residual:
            ptr_final = ptr_raw + tr[phys_col].to_numpy()[:, None]
            pva_final = pva_raw + va[phys_col].to_numpy()[:, None]
        else:
            ptr_final = ptr_raw
            pva_final = pva_raw

        tr_m = eval_split(tr[eval_col].to_numpy(), tr[pers_col].to_numpy(), ptr_final)
        va_m = eval_split(va[eval_col].to_numpy(), va[pers_col].to_numpy(), pva_final)

        pva_s = np.sort(pva_final, axis=1)
        aci_m = calibrate_aci_from_preds(va, va[eval_col].to_numpy(), pva_s[:, 0], pva_s[:, -1])

        gain = model.get_booster().get_score(importance_type="gain")
        tot_g = sum(gain.values()) or 1.0
        phys_gain_pct = 100.0 * gain.get(phys_col, 0.0) / tot_g

        print("  best_iter=%d | %s gain=%.2f%%" % (int(model.best_iteration), phys_col, phys_gain_pct))
        print("  TRAIN | RMSE=%.4f | Pers=%.4f | SS=%+.4f | PB=%.4f | RawCov90=%.2f%% | W90=%.4f | rawX=%.2f%%" % (
            tr_m["rmse"], tr_m["persistence_rmse"], tr_m["skill_score"], tr_m["pinball_mean"], 100*tr_m["raw_cov90"], tr_m["raw_width90"], 100*tr_m["raw_crossing_pct"]
        ))
        print("  VAL   | RMSE=%.4f | Pers=%.4f | SS=%+.4f | PB=%.4f | RawCov90=%.2f%% | W90=%.4f | rawX=%.2f%%" % (
            va_m["rmse"], va_m["persistence_rmse"], va_m["skill_score"], va_m["pinball_mean"], 100*va_m["raw_cov90"], va_m["raw_width90"], 100*va_m["raw_crossing_pct"]
        ))
        print("  ACI   | Cov90=%.2f%% | W90=%.4f (ratio=%.3fx) | q_hat_final=%+.4f" % (
            100*aci_m["val_coverage"]["aci"], aci_m["val_width90"]["aci"], aci_m["val_width90"]["inflation_ratio"], aci_m["q_hat_final"]
        ))

        metrics["horizons"][hname] = {
            "residual_mode": is_residual, "phys_feature": phys_col, "phys_gain_pct": phys_gain_pct,
            "best_iter": int(model.best_iteration), "n_features": len(fcols),
            "train": tr_m, "val": va_m,
        }
        aci_all[hname] = aci_m

    with open(os.path.join(STAGE3_DIR, "metrics_le2016.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(STAGE3_DIR, "aci_state.json"), "w", encoding="utf-8") as f:
        json.dump(aci_all, f, indent=2)

    # Honest Stage 1 vs Stage 3 delta table
    s1_m = json.load(open(os.path.join(STAGE1_DIR, "metrics_le2016.json"), encoding="utf-8"))
    s1_a = json.load(open(os.path.join(STAGE1_DIR, "aci_state.json"), encoding="utf-8"))
    print("\n=== HONEST STAGE 1 (mq_vec_d3) vs STAGE 3 (+PHYSICS) DELTA TABLE (VAL 2014-2016) ===")
    print("horizon      | S1_SS   S3_SS   dSS     | S1_RMSE S3_RMSE | S1_PB   S3_PB   dPB     | S1_RCov S3_RCov | S1_ACov S3_ACov | S1_AW90 S3_AW90 dAW90")
    print("-" * 124)
    for h in ["flash_20d", "seasonal_1m", "seasonal_3m"]:
        v1, v3 = s1_m["horizons"][h]["val"], metrics["horizons"][h]["val"]
        a1, a3 = s1_a[h], aci_all[h]
        print("%-12s | %+.4f %+.4f %+.4f | %.4f  %.4f  | %.4f  %.4f  %+.4f | %.2f%%  %.2f%%  | %.2f%%  %.2f%%  | %.4f  %.4f  %+.4f" % (
            h, v1["skill_score"], v3["skill_score"], v3["skill_score"]-v1["skill_score"],
            v1["rmse"], v3["rmse"],
            v1["pinball_mean"], v3["pinball_mean"], v3["pinball_mean"]-v1["pinball_mean"],
            100*v1["raw_cov90"], 100*v3["raw_cov90"],
            100*a1["val_coverage"]["aci"], 100*a3["val_coverage"]["aci"],
            a1["val_width90"]["aci"], a3["val_width90"]["aci"], a3["val_width90"]["aci"]-a1["val_width90"]["aci"]
        ))


if __name__ == "__main__":
    main()
