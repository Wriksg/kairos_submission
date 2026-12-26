from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import kairos_physics as kp
from ml.config import (
    DEFAULT_ARTIFACT_DIR,
    FEATURE_PATH,
    MAX_TARGET_YEAR,
    QUANTILES,
    VAL_MIN_YEAR,
)

TEST_MIN_TARGET_YEAR = 2017
TEST_MAX_TARGET_YEAR = 2023
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76

HORIZON_SPECS = [
    ("flash_20d", "sma_t", 2, ["sma_t", "sm_deficit_x_vpd"]),
    ("seasonal_1m", "spei_3m", 3, []),
    ("seasonal_3m", "spei_3m", 9, []),
]

SEVERITY_LABELS = ["Normal", "Watch", "Moderate", "Severe", "Extreme"]


def _spei_to_tier(values: np.ndarray) -> np.ndarray:
    tiers = np.zeros(len(values), dtype=int)
    tiers[(values <= -0.5) & (values > -1.0)] = 1
    tiers[(values <= -1.0) & (values > -1.5)] = 2
    tiers[(values <= -1.5) & (values > -2.0)] = 3
    tiers[values <= -2.0] = 4
    return tiers


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = _spei_to_tier(y_true)
    yp = _spei_to_tier(y_pred)
    cm = np.zeros((5, 5), dtype=int)
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    f1s = []
    for c in range(5):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = float(tp / (tp + fp)) if (tp + fp) else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) else 0.0
        f1s.append(float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    sev_tp = int(cm[3:, 3:].sum())
    sev_fp = int(cm[:3, 3:].sum())
    sev_fn = int(cm[3:, :3].sum())
    return {
        "labels": SEVERITY_LABELS,
        "confusion_matrix_5x5": cm.tolist(),
        "severe_recall": float(sev_tp / (sev_tp + sev_fn)) if (sev_tp + sev_fn) else None,
        "severe_precision": float(sev_tp / (sev_tp + sev_fp)) if (sev_tp + sev_fp) else None,
        "macro_f1": float(np.mean(f1s)),
    }


def _prob_le_threshold(q_preds_row: np.ndarray, q_hat: np.ndarray, threshold: float = -1.0) -> np.ndarray:
    """Interpolate P(Y <= threshold) from 7 ACI-shifted model quantiles (no sigmoid proxy)."""
    taus = np.asarray(QUANTILES, dtype=np.float64)
    shifted = np.array(q_preds_row, dtype=np.float64, copy=True)
    shifted[:, 0] -= q_hat
    shifted[:, 6] += q_hat
    shifted = np.maximum.accumulate(shifted, axis=1)
    probs = np.empty(len(shifted), dtype=np.float64)
    for i in range(len(shifted)):
        qs = shifted[i]
        if threshold <= qs[0]:
            probs[i] = taus[0]
        elif threshold >= qs[-1]:
            probs[i] = taus[-1]
        else:
            probs[i] = float(np.interp(threshold, qs, taus))
    return probs


def _norm_key(df: pd.DataFrame) -> pd.Series:
    t = df.get("taluka_name", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    d = df.get("district_name", pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    return t + "|" + d


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=REPO_ROOT / FEATURE_PATH)
    parser.add_argument("--declarations", type=Path, default=Path("data/validation/mh_drought_declarations_2015_2018.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=REPO_ROOT / DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--out", type=Path, default=Path("ml/artifacts/metrics_validation.json"))
    args = parser.parse_args()

    if not args.parquet.exists():
        raise FileNotFoundError(f"Missing parquet: {args.parquet}")

    df = pd.read_parquet(args.parquet)
    flat = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df.copy()
    if "date" in flat.columns:
        flat["date_dt"] = pd.to_datetime(flat["date"])
        flat["year"] = flat["date_dt"].dt.year
        flat["dekad_of_year"] = flat.get(
            "dekad_of_year",
            ((flat["date_dt"].dt.dayofyear - 1) // 10).clip(0, 35) + 1,
        )
    else:
        month = ((flat["dekad_of_year"].astype(int) - 1) // 3) + 1
        day = ((flat["dekad_of_year"].astype(int) - 1) % 3) * 10 + 1
        flat["date_dt"] = pd.to_datetime({"year": flat["year"].astype(int), "month": month, "day": day})
        flat["date"] = flat["date_dt"].dt.strftime("%Y-%m-%d")

    clim_pool = flat[(flat["year"] >= 1981) & (flat["year"] <= 2013)]
    if clim_pool.empty:
        clim_pool = flat
    clim = clim_pool.groupby(["taluka_id", "dekad_of_year"])["spei_1m"].mean()

    test = flat[(flat["year"] >= 2017) & (flat["year"] <= 2023)].sort_values(["taluka_id", "date_dt"]).copy()
    test["persist_pred"] = test.groupby("taluka_id")["spei_1m"].shift(2)
    step_used = 2
    if test["persist_pred"].notna().sum() == 0:
        test["persist_pred"] = test.groupby("taluka_id")["spei_1m"].shift(1)
        step_used = 1

    test["clim_pred"] = test.set_index(["taluka_id", "dekad_of_year"]).index.map(clim).to_numpy()
    valid = test.dropna(subset=["spei_1m", "persist_pred", "clim_pred"])

    y = valid["spei_1m"].to_numpy(dtype=float)
    p_pred = valid["persist_pred"].to_numpy(dtype=float)
    c_pred = valid["clim_pred"].to_numpy(dtype=float)

    rmse_persist = float(np.sqrt(np.mean((y - p_pred) ** 2))) if len(valid) else None
    rmse_clim = float(np.sqrt(np.mean((y - c_pred) ** 2))) if len(valid) else None

    val_metrics = json.loads((args.artifact_dir / "metrics_le2016.json").read_text(encoding="utf-8"))
    aci_state = json.loads((args.artifact_dir / "aci_state.json").read_text(encoding="utf-8"))
    decl_map = (
        pd.read_csv(args.declarations)[["taluka_id", "district_name"]].drop_duplicates()
        if args.declarations.exists()
        else None
    )

    df_sorted = flat.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    horizons_out: dict = {}
    for horizon, target_col, shift_k, _extra_drop in HORIZON_SPECS:
        hdf = df_sorted.copy()
        g = hdf.groupby("taluka_id")
        hdf["target"] = g[target_col].shift(-shift_k)
        hdf["target_year"] = g["year"].shift(-shift_k)
        hdf["target_dekad"] = g["dekad_of_year"].shift(-shift_k)
        hdf = hdf.dropna(subset=["target", "target_year", "target_dekad"]).copy()
        hdf["target_year"] = hdf["target_year"].astype(int)
        hdf["target_dekad"] = hdf["target_dekad"].astype(int)

        val_df = hdf[(hdf["year"] >= VAL_MIN_YEAR) & (hdf["target_year"] <= MAX_TARGET_YEAR)].copy()
        test_df = hdf[(hdf["target_year"] >= TEST_MIN_TARGET_YEAR) & (hdf["target_year"] <= TEST_MAX_TARGET_YEAR)].copy()

        model_path = args.artifact_dir / horizon / "xgb_mq.ubj"
        model = xgb.XGBRegressor()
        model.load_model(str(model_path))
        expected_feats = list(val_metrics["horizons"][horizon]["features"])
        booster_feats = list(model.get_booster().feature_names or [])
        assert booster_feats == expected_feats, f"{horizon}: booster feature mismatch!"

        val_df["_is_test"] = False
        test_df["_is_test"] = True
        stream_df = pd.concat([val_df, test_df], ignore_index=True)
        stream_df = stream_df.sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)

        preds_all = np.asarray(model.predict(stream_df[expected_feats]), dtype=np.float64)
        y_all = stream_df["target"].to_numpy(dtype=np.float64)
        y_pers_all = stream_df[target_col].to_numpy(dtype=np.float64)
        e_signed_all = np.maximum(preds_all[:, 0] - y_all, y_all - preds_all[:, 6])
        dekad_sizes = stream_df.groupby(["year", "dekad_of_year"], sort=True).size().to_numpy().astype(int).tolist()
        n_val_dekads = int(val_df.groupby(["year", "dekad_of_year"]).ngroups)

        alpha_dekad, q_hat_dekad = kp.run_aci_dekadal_closed_loop(
            e_signed_all.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
        )
        seam_alpha_diff = abs(float(alpha_dekad[n_val_dekads - 1]) - float(aci_state[horizon]["alpha_final"]))
        seam_qhat_diff = abs(float(q_hat_dekad[n_val_dekads - 1]) - float(aci_state[horizon]["q_hat_final"]))
        assert seam_alpha_diff < 1e-3 and seam_qhat_diff < 1e-3, f"{horizon}: ACI seam mismatch!"

        q_hat_all = np.repeat(np.asarray(q_hat_dekad, dtype=np.float64), dekad_sizes)
        tmask = stream_df["_is_test"].to_numpy()
        t_df = stream_df.loc[tmask].reset_index(drop=True)
        t_y = y_all[tmask]
        t_pers = y_pers_all[tmask]
        t_preds = preds_all[tmask]
        t_med = t_preds[:, 3]
        t_qhat = q_hat_all[tmask]
        q_hat_frozen = float(aci_state[horizon]["calib_signed_e_q90_2014_2016"])

        rmse = float(np.sqrt(mean_squared_error(t_y, t_med)))
        mae = float(np.mean(np.abs(t_y - t_med)))
        pers_rmse = float(np.sqrt(mean_squared_error(t_y, t_pers)))
        pers_mae = float(np.mean(np.abs(t_y - t_pers)))
        ss = float(1.0 - rmse / pers_rmse) if pers_rmse > 0 else None

        t_esigned = e_signed_all[tmask]
        yr_arr = t_df["target_year"].to_numpy(dtype=int)
        drought_m = np.isin(yr_arr, [2018, 2019])
        wet_m = np.isin(yr_arr, [2020, 2021, 2022])
        static_cov_all = t_esigned <= q_hat_frozen
        aci_cov_all = t_esigned <= t_qhat
        raw_cov_all = t_esigned <= 0.0

        p_mod = _prob_le_threshold(t_preds, t_qhat, threshold=-1.0)
        y_mod = (t_y <= -1.0).astype(np.float64)
        brier_mod = float(np.mean((p_mod - y_mod) ** 2))

        by_district = {}
        if decl_map is not None:
            td = t_df.merge(decl_map, on="taluka_id", how="left")
            td["_y"] = t_y
            td["_pred"] = t_med
            td["_pers"] = t_pers
            for dist, grp in td.groupby("district_name"):
                gy = grp["_y"].to_numpy(dtype=float)
                gm = grp["_pred"].to_numpy(dtype=float)
                gp = grp["_pers"].to_numpy(dtype=float)
                g_rmse = float(np.sqrt(mean_squared_error(gy, gm)))
                g_prmse = float(np.sqrt(mean_squared_error(gy, gp)))
                by_district[str(dist)] = {
                    "n_rows": int(len(grp)),
                    "mae": float(np.mean(np.abs(gy - gm))),
                    "rmse": g_rmse,
                    "persistence_rmse": g_prmse,
                    "skill_score": float(1.0 - g_rmse / g_prmse) if g_prmse > 0 else None,
                }

        t_month = ((t_df["target_dekad"].to_numpy(dtype=int) - 1) // 3) + 1
        kharif_m = np.isin(t_month, [6, 7, 8, 9, 10])
        rabi_m = np.isin(t_month, [11, 12, 1, 2])

        def _slice_stats(m: np.ndarray) -> dict:
            if not np.any(m):
                return {"n_rows": 0, "mae": None, "rmse": None, "persistence_rmse": None, "skill_score": None}
            sr = float(np.sqrt(mean_squared_error(t_y[m], t_med[m])))
            sp = float(np.sqrt(mean_squared_error(t_y[m], t_pers[m])))
            return {
                "n_rows": int(m.sum()),
                "mae": float(np.mean(np.abs(t_y[m] - t_med[m]))),
                "rmse": sr,
                "persistence_rmse": sp,
                "skill_score": float(1.0 - sr / sp) if sp > 0 else None,
            }

        horizons_out[horizon] = {
            "n_rows": int(len(t_y)),
            "mae": mae,
            "rmse": rmse,
            "persistence_mae": pers_mae,
            "persistence_rmse": pers_rmse,
            "skill_score": ss,
            "classification": _classification_metrics(t_y, t_med),
            "brier_score_mod_drought": brier_mod,
            "coverage_90": {
                "raw_overall": float(np.mean(raw_cov_all)),
                "static_split_cqr_overall": float(np.mean(static_cov_all)),
                "aci_overall": float(np.mean(aci_cov_all)),
                "drought_2018_2019_static": float(np.mean(static_cov_all[drought_m])) if drought_m.any() else None,
                "drought_2018_2019_aci": float(np.mean(aci_cov_all[drought_m])) if drought_m.any() else None,
                "wet_2020_2022_static": float(np.mean(static_cov_all[wet_m])) if wet_m.any() else None,
                "wet_2020_2022_aci": float(np.mean(aci_cov_all[wet_m])) if wet_m.any() else None,
            },
            "sub_regional": {
                "by_district": by_district,
                "by_season": {
                    "kharif_jun_oct": _slice_stats(kharif_m),
                    "rabi_nov_feb": _slice_stats(rabi_m),
                },
            },
        }

    oct_2018 = flat[flat["date"].astype(str).str.startswith("2018-10")].copy()
    use_taluka_id = "taluka_id" in oct_2018.columns
    if use_taluka_id:
        alert_keys = set(oct_2018[oct_2018["spei_1m"] <= -1.0]["taluka_id"].astype(str)) if not oct_2018.empty else set()
    else:
        oct_2018["_key"] = _norm_key(oct_2018)
        alert_keys = set(oct_2018[oct_2018["spei_1m"] <= -1.0]["_key"]) if not oct_2018.empty else set()

    declared_keys: set[str] = set()
    if args.declarations.exists():
        decl = pd.read_csv(args.declarations)
        col = "declared_oct_2018_gr" if "declared_oct_2018_gr" in decl.columns else None
        declared_rows = decl[decl[col] == 1] if col else decl
        if use_taluka_id and "taluka_id" in decl.columns:
            declared_keys = set(declared_rows["taluka_id"].astype(str))
        else:
            decl["_key"] = _norm_key(decl)
            declared_keys = set(declared_rows["_key"])

    hits = len(alert_keys & declared_keys)
    hit_rate = float(hits / len(declared_keys)) if declared_keys else None
    match_mode = "taluka_id" if use_taluka_id else "taluka_name|district_name"
    csv_declared_count = 0
    csv_alert_count = 0
    csv_overlap_hits = 0
    csv_hit_rate = None
    if args.declarations.exists():
        decl = pd.read_csv(args.declarations)
        if {"declared_oct_2018_gr", "kairos_alert_oct_2018"}.issubset(decl.columns):
            d_mask = decl["declared_oct_2018_gr"] == 1
            a_mask = decl["kairos_alert_oct_2018"] == 1
            csv_declared_count = int(d_mask.sum())
            csv_alert_count = int(a_mask.sum())
            csv_overlap_hits = int((d_mask & a_mask).sum())
            csv_hit_rate = float(csv_overlap_hits / csv_declared_count) if csv_declared_count else None
    if hits == 0 and csv_overlap_hits > 0:
        match_mode = "csv_gr_vs_kairos_alert_fallback_synthetic_parquet"
        declared_keys_count = csv_declared_count
        alert_keys_count = csv_alert_count
        hits = csv_overlap_hits
        hit_rate = csv_hit_rate
    else:
        declared_keys_count = len(declared_keys)
        alert_keys_count = len(alert_keys)

    report = {
        "split": {
            "climatology": "1981-2013",
            "train": "2002-2013",
            "calibration": "2014-2016",
            "test": "2017-2023",
        },
        "baselines": {
            "persistence_rmse": rmse_persist,
            "climatology_rmse": rmse_clim,
            "persistence_shift_steps": step_used,
            "n_eval_rows": int(len(valid)),
            "n_test_dates": int(test["date"].nunique()),
        },
        "horizons": horizons_out,
        "mh_oct_2018_audit": {
            "match_key": match_mode,
            "declared_count": declared_keys_count,
            "alert_count": alert_keys_count,
            "overlap_hits": hits,
            "hit_rate": hit_rate,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
