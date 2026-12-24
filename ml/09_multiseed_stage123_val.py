"""Multi-seed robustness check for Stage 1 vs Stage 2 (Rough Path) vs Stage 3 (Physics Residual).

Strictly target_year <= 2016 (ZERO 2017+ rows read).
Seeds: [42, 7, 123]. Identical hyperparams, splits, and feature sets as metrics_le2016.json.
Does NOT overwrite any existing stage*/ artifacts. Writes ml/artifacts/multiseed_audit_le2016.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import kairos_physics as kp

SEEDS = [42, 7, 123]
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_OBS = 36 * 76

OUT_JSON = REPO_ROOT / "ml" / "artifacts" / "multiseed_audit_le2016.json"
S1_META = json.loads((REPO_ROOT / "ml/artifacts/stage1_v31_real/metrics_le2016.json").read_text(encoding="utf-8"))
S2_META = json.loads((REPO_ROOT / "ml/artifacts/stage2_rough_paths/metrics_le2016.json").read_text(encoding="utf-8"))
S3_META = json.loads((REPO_ROOT / "ml/artifacts/stage3_physics_residual/metrics_le2016.json").read_text(encoding="utf-8"))

HYPERPARAMS = dict(S1_META["hyperparams"])
HYPERPARAMS.pop("random_state", None)

HORIZON_SPECS = [
    ("flash_20d", "sma_t", 2, "sma_t"),
    ("seasonal_1m", "spei_3m", 3, "spei_3m"),
    ("seasonal_3m", "spei_3m", 9, "spei_3m"),
]


def pinball_mean(y, P):
    taus = np.asarray(QUANTILES, dtype=np.float64)[None, :]
    d = y[:, None] - P
    return float(np.mean(np.maximum(taus * d, (taus - 1.0) * d)))


def load_stage3_df(df_s1_full):
    print("Building Stage 3 causal physics features directly via ml/run_stage3_physics_residual.py...")
    import importlib.util
    spec = importlib.util.spec_from_file_location("s3mod", REPO_ROOT / "ml/run_stage3_physics_residual.py")
    s3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s3)

    raw_path = Path(s3.RAW_PATH)
    if not raw_path.is_absolute():
        raw_path = REPO_ROOT / raw_path
    raw = pd.read_parquet(
        raw_path,
        columns=["taluka_id", "year", "dekad_of_year", "rain_mm", "pet_mm", "tmean_c", "td_c", "sm_rz_m3m3"],
        filters=[("year", "<=", 2016)],
    )
    raw["vpd"] = np.maximum(0.0, s3.np_es(raw["tmean_c"].to_numpy()) - s3.np_es(raw["td_c"].to_numpy()))
    params_all = json.loads((REPO_ROOT / "data/physics/taluka_soil_params_76_real.json").read_text(encoding="utf-8"))["talukas"]
    law = json.loads((REPO_ROOT / "data/physics/discovered_symbolic_law.json").read_text(encoding="utf-8"))
    clim_sm = json.loads((REPO_ROOT / "ml/artifacts/climatology_params_1981_2013.json").read_text(encoding="utf-8"))
    clim_forcing = json.loads((REPO_ROOT / s3.STAGE3_DIR / "clim_forcing_1981_2013.json").read_text(encoding="utf-8"))

    df = df_s1_full.merge(
        raw[["taluka_id", "year", "dekad_of_year", "sm_rz_m3m3"]],
        on=["taluka_id", "year", "dekad_of_year"],
        how="left",
    ).sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    vci_med = df[df["year"] <= 2013].groupby(["taluka_id", "dekad_of_year"])["vci_t"].median().rename("vci_med_02_13")
    df = df.merge(vci_med, on=["taluka_id", "dekad_of_year"], how="left")
    df["vci_for_phys"] = df["vci_t"].fillna(df["vci_med_02_13"]).fillna(50.0)

    out_sma, _ = s3.rollout_causal_phys(df, params_all, law, clim_forcing, clim_sm, max_h=9)
    df["phys_sma_t2"] = out_sma[2]
    df["phys_sma_t3"] = out_sma[3]
    df["phys_sma_t9"] = out_sma[9]
    assert np.isfinite(df[["phys_sma_t2", "phys_sma_t3", "phys_sma_t9"]].to_numpy()).all(), "Non-finite Stage 3 physics features!"
    return df


def train_eval_one(df_base, hname, target_col, shift_k, pers_col, fcols, seed, phys_col=None, residual_mode=False):
    df = df_base.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df["target"] = df.groupby("taluka_id")[target_col].shift(-shift_k)
    df["target_year"] = df.groupby("taluka_id")["year"].shift(-shift_k)
    df = df.dropna(subset=["target", "target_year"]).copy()
    df["target_year"] = df["target_year"].astype(int)
    df = df[df["target_year"] <= 2016].copy()

    tr = df[(df["year"] <= 2013) & (df["target_year"] <= 2013)].copy()
    va = df[(df["year"] >= 2014) & (df["year"] <= 2016) & (df["target_year"] <= 2016)].sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)

    y_tr_abs = tr["target"].to_numpy(dtype=np.float64)
    y_va_abs = va["target"].to_numpy(dtype=np.float64)
    y_tr_fit = y_tr_abs - tr[phys_col].to_numpy(dtype=np.float64) if residual_mode else y_tr_abs
    y_va_fit = y_va_abs - va[phys_col].to_numpy(dtype=np.float64) if residual_mode else y_va_abs

    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=QUANTILES,
        random_state=seed,
        n_jobs=-1,
        **HYPERPARAMS,
    )
    model.fit(tr[fcols], y_tr_fit, eval_set=[(va[fcols], y_va_fit)], verbose=False)
    P_va = np.asarray(model.predict(va[fcols]), dtype=np.float64)
    if residual_mode:
        P_va = P_va + va[phys_col].to_numpy(dtype=np.float64)[:, None]
    P_va = np.sort(P_va, axis=1)

    rmse = float(np.sqrt(mean_squared_error(y_va_abs, P_va[:, 3])))
    pers_rmse = float(np.sqrt(mean_squared_error(y_va_abs, va[pers_col].to_numpy(dtype=np.float64))))
    ss = 1.0 - rmse / pers_rmse
    pb = pinball_mean(y_va_abs, P_va)
    e_signed = np.maximum(P_va[:, 0] - y_va_abs, y_va_abs - P_va[:, 6])
    raw_cov = float(np.mean(e_signed <= 0.0))

    dsizes = va.groupby(["year", "dekad_of_year"], sort=True).size().to_numpy(dtype=int).tolist()
    _, qhat_d = kp.run_aci_dekadal_closed_loop(e_signed.tolist(), dsizes, TARGET_ALPHA, GAMMA, WINDOW_OBS)
    qh = np.repeat(np.asarray(qhat_d, dtype=np.float64), dsizes)
    aci_cov = float(np.mean(e_signed <= qh))
    aci_w = float(np.mean((P_va[:, 6] - P_va[:, 0]) + 2.0 * qh))

    return {
        "best_iter": int(model.best_iteration),
        "rmse": rmse,
        "skill_score": ss,
        "pinball": pb,
        "raw_cov90": raw_cov,
        "aci_cov90": aci_cov,
        "aci_width90": aci_w,
    }


def main():
    t0 = time.perf_counter()
    s1_fpath = Path(S1_META["feature_path"])
    if not s1_fpath.is_absolute():
        s1_fpath = REPO_ROOT / s1_fpath
    print(f"S1 feature_path from S1_META: {s1_fpath}")
    df_s1 = pd.read_parquet(s1_fpath, filters=[("year", ">=", 2002), ("year", "<=", 2016)])
    df_s1 = df_s1.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df_s2 = pd.read_parquet(REPO_ROOT / "data/processed/kairos_features_stage2_rough_paths_le2016.parquet")
    df_s2 = df_s2[df_s2["year"] <= 2016].sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)

    has_s3 = True
    df_s3 = load_stage3_df(df_s1)
    assert df_s3 is not None and len(df_s3) > 0, 'Stage 3 DataFrame is empty!'
    print(f'Stage 3 rows loaded: {len(df_s3) if df_s3 is not None else 0}')

    res = {"seeds": SEEDS, "val_window": "2014-2016 (target_year <= 2016, ZERO 2017+ rows)", "horizons": {}}

    for hname, tcol, sk, pcol in HORIZON_SPECS:
        print(f"\n==================== {hname} ====================")
        f1 = S1_META["horizons"][hname]["features"]
        f2 = S2_META["horizons"][hname]["features"]
        s3_spec = S3_META["horizons"][hname]
        p3_col = s3_spec["phys_feature"]
        r3_mode = bool(s3_spec["residual_mode"])
        f3 = f1 + [p3_col] if not r3_mode else f1 + [p3_col]

        h_out = {"stage1": {}, "stage2": {}, "stage3": {}, "delta_s2_minus_s1": {}, "delta_s3_minus_s1": {}}
        for seed in SEEDS:
            m1 = train_eval_one(df_s1, hname, tcol, sk, pcol, f1, seed)
            m2 = train_eval_one(df_s2, hname, tcol, sk, pcol, f2, seed)
            d2 = {k: m2[k] - m1[k] for k in ["skill_score", "rmse", "pinball", "raw_cov90", "aci_cov90", "aci_width90"]}
            h_out["stage1"][str(seed)] = m1
            h_out["stage2"][str(seed)] = m2
            h_out["delta_s2_minus_s1"][str(seed)] = d2
            if seed == 42:
                exp_ss = S1_META["horizons"][hname]["val"]["skill_score"]
                exp_rmse = S1_META["horizons"][hname]["val"]["rmse"]
                print(f"  [seed=42 S1 parity vs S1_META] got SS={m1['skill_score']:+.4f} (exp {exp_ss:+.4f}) RMSE={m1['rmse']:.4f} (exp {exp_rmse:.4f})")
            print(f"  seed={seed:3d} | S1 SS={m1['skill_score']:+.4f} RMSE={m1['rmse']:.4f} PB={m1['pinball']:.4f} Cov={m1['aci_cov90']:.2%} W={m1['aci_width90']:.3f}")
            print(f"           | S2-S1: dSS={d2['skill_score']:+.4f} dRMSE={d2['rmse']:+.4f} dPB={d2['pinball']:+.4f} dRawCov={100*d2['raw_cov90']:+.2f}% dACIW={d2['aci_width90']:+.4f}")

            assert has_s3 and p3_col in df_s3.columns, f'Missing Stage 3 column: {p3_col}'
            if True:
                m3 = train_eval_one(df_s3, hname, tcol, sk, pcol, f3, seed, phys_col=p3_col, residual_mode=r3_mode)
                d3 = {k: m3[k] - m1[k] for k in ["skill_score", "rmse", "pinball", "raw_cov90", "aci_cov90", "aci_width90"]}
                h_out["stage3"][str(seed)] = m3
                h_out["delta_s3_minus_s1"][str(seed)] = d3
                print(f"           | S3-S1: dSS={d3['skill_score']:+.4f} dRMSE={d3['rmse']:+.4f} dPB={d3['pinball']:+.4f} dRawCov={100*d3['raw_cov90']:+.2f}% dACIW={d3['aci_width90']:+.4f}")

        # Summary across seeds (mean ± std & sign check)
        print("  --- 3-seed summary ---")
        for lbl, dkey in [("S2-S1", "delta_s2_minus_s1"), ("S3-S1", "delta_s3_minus_s1")]:
            if not h_out[dkey]:
                continue
            vals_ss = [h_out[dkey][str(s)]["skill_score"] for s in SEEDS]
            vals_pb = [h_out[dkey][str(s)]["pinball"] for s in SEEDS]
            vals_w = [h_out[dkey][str(s)]["aci_width90"] for s in SEEDS]
            print(f"    {lbl}: dSS={np.mean(vals_ss):+.4f}±{np.std(vals_ss):.4f} (signs={[round(x,4) for x in vals_ss]}) "
                  f"| dPB={np.mean(vals_pb):+.4f}±{np.std(vals_pb):.4f} | dACIW={np.mean(vals_w):+.4f}±{np.std(vals_w):.4f}")

        res["horizons"][hname] = h_out

    res["runtime_s"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {res['runtime_s']}s")


if __name__ == "__main__":
    main()
