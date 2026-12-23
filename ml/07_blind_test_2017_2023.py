import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm as sp_norm
from sklearn.metrics import mean_squared_error

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import kairos_physics as kp
from ml.config import (
    DEFAULT_ARTIFACT_DIR,
    FEATURE_PATH,
    MAX_TARGET_YEAR,
    QUANTILES,
    VAL_MIN_YEAR,
)

ARTIFACT_DIR = REPO_ROOT / DEFAULT_ARTIFACT_DIR
OUT_PATH = ARTIFACT_DIR / "metrics_test_2017_2023.json"
VAL_METRICS_PATH = ARTIFACT_DIR / "metrics_le2016.json"
ACI_STATE_PATH = ARTIFACT_DIR / "aci_state.json"

TEST_MIN_TARGET_YEAR = 2017
TEST_MAX_TARGET_YEAR = 2023
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76

HORIZON_SPECS = [
    ("flash_20d", "sma_t", 2, ["sma_t", "sm_deficit_x_vpd"], 1),
    ("seasonal_1m", "spei_3m", 3, [], 2),
    ("seasonal_3m", "spei_3m", 9, [], 8),
]


def pinball_loss(y, q_pred, tau):
    diff = y - q_pred
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def compute_dm_hac(d_series, max_lag):
    """Two-sided Diebold-Mariano test on dekadal-mean MSE diff (KAIROS - Persistence).
    Negative dm_stat means KAIROS has lower MSE than Persistence.
    """
    d = np.asarray(d_series, dtype=np.float64)
    n_t = len(d)
    d_bar = float(np.mean(d))
    dc = d - d_bar
    hac = float(np.dot(dc, dc) / n_t)
    for k in range(1, max_lag + 1):
        if k >= n_t:
            break
        gk = float(np.dot(dc[k:], dc[:-k]) / n_t)
        w = 1.0 - k / (max_lag + 1.0)  # Bartlett weights
        hac += 2.0 * w * gk
    hac = max(hac, 1e-18)
    dm_stat = float(d_bar / np.sqrt(hac / n_t))
    p_val = float(2.0 * sp_norm.sf(abs(dm_stat)))
    return {
        "n_dekads": int(n_t),
        "hac_lag": int(max_lag),
        "mean_mse_diff_kairos_minus_pers": d_bar,
        "dm_stat": dm_stat,
        "p_value_two_sided": p_val,
    }


def score_slice(y, y_pers, preds, q_hat_row, q_hat_frozen):
    y_med = preds[:, 3]
    q05 = preds[:, 0]
    q95 = preds[:, 6]

    rmse = float(np.sqrt(mean_squared_error(y, y_med)))
    pers_rmse = float(np.sqrt(mean_squared_error(y, y_pers)))
    ss = float(1.0 - rmse / pers_rmse) if pers_rmse > 0 else float("nan")

    pb_by_q = {
        f"q{int(round(tau * 100)):02d}": pinball_loss(y, preds[:, i], tau)
        for i, tau in enumerate(QUANTILES)
    }
    pb_vec = np.array([pb_by_q[f"q{int(round(tau * 100)):02d}"] for tau in QUANTILES], dtype=np.float64)
    pb_mean = float(np.mean(pb_vec))
    taus = np.asarray(QUANTILES, dtype=np.float64)
    crps_7q_trapz = float(np.trapezoid(2.0 * pb_vec, taus))
    crps_7q_scaled = float(crps_7q_trapz / (taus[-1] - taus[0]))

    raw_width = q95 - q05
    raw_crossings = int(np.sum(np.any(np.diff(preds, axis=1) < -1e-6, axis=1)))
    e_signed = np.maximum(q05 - y, y - q95)
    raw_cov90 = float(np.mean(e_signed <= 0.0))
    raw_w90 = float(np.mean(raw_width))

    aci_cov90 = float(np.mean(e_signed <= q_hat_row))
    aci_w90 = float(np.mean(raw_width + 2.0 * q_hat_row))

    frozen_cov90 = float(np.mean(e_signed <= q_hat_frozen))
    frozen_w90 = float(np.mean(raw_width + 2.0 * q_hat_frozen))

    return {
        "n_rows": int(len(y)),
        "rmse": rmse,
        "persistence_rmse": pers_rmse,
        "skill_score": ss,
        "pinball_mean": pb_mean,
        "pinball_by_q": pb_by_q,
        "crps_7q_trapz_05_95": crps_7q_trapz,
        "crps_7q_normalized": crps_7q_scaled,
        "raw_cov90": raw_cov90,
        "raw_width90": raw_w90,
        "raw_crossings": raw_crossings,
        "raw_crossing_pct": float(100.0 * raw_crossings / len(y)) if len(y) else 0.0,
        "aci_cov90": aci_cov90,
        "aci_width90": aci_w90,
        "aci_inflation_ratio": float(aci_w90 / raw_w90) if raw_w90 > 0 else float("nan"),
        "frozen_val_cqr_cov90": frozen_cov90,
        "frozen_val_cqr_width90": frozen_w90,
    }


def main():
    if OUT_PATH.exists():
        raise FileExistsError(f"ONE-SHOT GUARD: {OUT_PATH} already exists. Refusing to re-run.")
    assert MAX_TARGET_YEAR == 2016, f"Expected intact MAX_TARGET_YEAR==2016, got {MAX_TARGET_YEAR}"

    val_metrics = json.loads(VAL_METRICS_PATH.read_text(encoding="utf-8"))
    aci_state = json.loads(ACI_STATE_PATH.read_text(encoding="utf-8"))

    print("==========================================================================")
    print("ONE-SHOT BLIND TEST EVALUATION (2017 <= target_year <= 2023)")
    print(f"Artifact dir: {ARTIFACT_DIR}")
    print(f"Output file:  {OUT_PATH} (write-once)")
    print(f"ml/config.py MAX_TARGET_YEAR kept intact: {MAX_TARGET_YEAR}")
    print("==========================================================================")

    df_raw = pd.read_parquet(REPO_ROOT / FEATURE_PATH)
    df_raw = df_raw.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)

    results = {
        "evaluation_type": "one_shot_blind_test",
        "mode": "mq_vec_d3",
        "artifact_dir": str(DEFAULT_ARTIFACT_DIR),
        "feature_path": str(FEATURE_PATH),
        "config_max_target_year_kept_intact": int(MAX_TARGET_YEAR),
        "test_target_years": [TEST_MIN_TARGET_YEAR, TEST_MAX_TARGET_YEAR],
        "aci_warmup_years": [int(VAL_MIN_YEAR), int(MAX_TARGET_YEAR)],
        "aci_mode": "global_dekadal_closed_loop_signed_cqr_continued_from_val",
        "aci_params": {"target_alpha": TARGET_ALPHA, "gamma": GAMMA, "window_dekads": WINDOW_DEKADS},
        "horizons": {},
    }

    for horizon, target_col, shift_k, extra_drop, dm_lag in HORIZON_SPECS:
        print(f"\n--- HORIZON: {horizon} (target={target_col}, shift=-{shift_k}, dm_lag={dm_lag}) ---")
        df = df_raw.copy()
        g = df.groupby("taluka_id")
        df["target"] = g[target_col].shift(-shift_k)
        df["target_year"] = g["year"].shift(-shift_k)
        df["target_dekad"] = g["dekad_of_year"].shift(-shift_k)
        df = df.dropna(subset=["target", "target_year", "target_dekad"]).copy()
        df["target_year"] = df["target_year"].astype(int)
        df["target_dekad"] = df["target_dekad"].astype(int)

        val_df = df[(df["year"] >= VAL_MIN_YEAR) & (df["target_year"] <= MAX_TARGET_YEAR)].copy()
        test_df = df[(df["target_year"] >= TEST_MIN_TARGET_YEAR) & (df["target_year"] <= TEST_MAX_TARGET_YEAR)].copy()

        # Hard zero-overlap & boundary assertions
        val_keys = set(zip(val_df["taluka_id"], val_df["target_year"], val_df["target_dekad"]))
        test_keys = set(zip(test_df["taluka_id"], test_df["target_year"], test_df["target_dekad"]))
        assert val_keys.isdisjoint(test_keys), f"{horizon}: OVERLAP between val and test target keys!"
        assert test_df["target_year"].min() >= TEST_MIN_TARGET_YEAR
        assert test_df["target_year"].max() <= TEST_MAX_TARGET_YEAR

        # Confirm exact feature list matches saved Stage 1 model and metrics_le2016.json
        model_path = ARTIFACT_DIR / horizon / "xgb_mq.ubj"
        model = xgb.XGBRegressor()
        model.load_model(str(model_path))
        expected_feats = list(val_metrics["horizons"][horizon]["features"])
        booster_feats = list(model.get_booster().feature_names or [])
        assert booster_feats == expected_feats, f"{horizon}: booster feature mismatch!"

        # Combine val (causal warm-up) + test strictly in chronological order
        val_df["_is_test"] = False
        test_df["_is_test"] = True
        stream_df = pd.concat([val_df, test_df], ignore_index=True)
        stream_df = stream_df.sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)

        # Ensure every val row strictly precedes every test row
        last_val_pos = int(np.where(~stream_df["_is_test"].values)[0].max())
        first_test_pos = int(np.where(stream_df["_is_test"].values)[0].min())
        assert last_val_pos < first_test_pos, f"{horizon}: non-chronological val/test seam!"

        preds_all = np.asarray(model.predict(stream_df[expected_feats]), dtype=np.float64)
        assert preds_all.ndim == 2 and preds_all.shape[1] == 7, f"{horizon}: unexpected pred shape {preds_all.shape}"
        y_all = stream_df["target"].values.astype(np.float64)
        y_pers_all = stream_df[target_col].values.astype(np.float64)
        assert np.all(np.isfinite(preds_all)) and np.all(np.isfinite(y_all)) and np.all(np.isfinite(y_pers_all))

        e_signed_all = np.maximum(preds_all[:, 0] - y_all, y_all - preds_all[:, 6])
        dekad_sizes = stream_df.groupby(["year", "dekad_of_year"], sort=True).size().values.astype(int).tolist()
        n_val_dekads = int(val_df.groupby(["year", "dekad_of_year"]).ngroups)
        n_test_dekads = int(len(dekad_sizes) - n_val_dekads)

        alpha_dekad, q_hat_dekad = kp.run_aci_dekadal_closed_loop(
            e_signed_all.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
        )
        seam_alpha_diff = abs(float(alpha_dekad[n_val_dekads - 1]) - float(aci_state[horizon]["alpha_final"]))
        seam_qhat_diff = abs(float(q_hat_dekad[n_val_dekads - 1]) - float(aci_state[horizon]["q_hat_final"]))
        print(
            f"  ACI val-seam parity | |d_alpha|={seam_alpha_diff:.2e} | |d_q_hat|={seam_qhat_diff:.2e} "
            f"(val_dekads={n_val_dekads}, test_dekads={n_test_dekads})"
        )
        assert seam_alpha_diff < 1e-3 and seam_qhat_diff < 1e-3, f"{horizon}: ACI seam mismatch!"

        q_hat_all = np.repeat(np.asarray(q_hat_dekad, dtype=np.float64), dekad_sizes)
        tmask = stream_df["_is_test"].values

        t_df = stream_df.loc[tmask].reset_index(drop=True)
        t_y = y_all[tmask]
        t_pers = y_pers_all[tmask]
        t_preds = preds_all[tmask]
        t_qhat = q_hat_all[tmask]
        q_hat_frozen = float(aci_state[horizon]["calib_signed_e_q90_2014_2016"])

        overall = score_slice(t_y, t_pers, t_preds, t_qhat, q_hat_frozen)

        # Dekadal-mean MSE differential for Diebold-Mariano (avoids spatial pseudoreplication)
        dm_df = pd.DataFrame({
            "target_year": t_df["target_year"].values,
            "target_dekad": t_df["target_dekad"].values,
            "mse_diff": (t_y - t_preds[:, 3]) ** 2 - (t_y - t_pers) ** 2,
        })
        dm_series = dm_df.groupby(["target_year", "target_dekad"], sort=True)["mse_diff"].mean().values
        dm_res = compute_dm_hac(dm_series, dm_lag)

        # Breakdown by target_year (2017..2023)
        by_year = {}
        for yr in range(TEST_MIN_TARGET_YEAR, TEST_MAX_TARGET_YEAR + 1):
            m = (t_df["target_year"].values == yr)
            if np.any(m):
                by_year[str(yr)] = score_slice(t_y[m], t_pers[m], t_preds[m], t_qhat[m], q_hat_frozen)

        # Breakdown by target_season (monsoon d16-d27 vs non-monsoon)
        is_monsoon = (t_df["target_dekad"].values >= 16) & (t_df["target_dekad"].values <= 27)
        by_season = {
            "monsoon_d16_d27": score_slice(t_y[is_monsoon], t_pers[is_monsoon], t_preds[is_monsoon], t_qhat[is_monsoon], q_hat_frozen),
            "non_monsoon": score_slice(t_y[~is_monsoon], t_pers[~is_monsoon], t_preds[~is_monsoon], t_qhat[~is_monsoon], q_hat_frozen),
        }

        val_ref = val_metrics["horizons"][horizon]["val"]
        results["horizons"][horizon] = {
            "model_path": str(model_path.relative_to(REPO_ROOT)),
            "n_features": len(expected_feats),
            "n_val_warmup_rows": int(len(val_df)),
            "n_test_dekads": n_test_dekads,
            "seam_parity": {"abs_alpha_diff": seam_alpha_diff, "abs_q_hat_diff": seam_qhat_diff},
            "aci_test_alpha_final": float(alpha_dekad[-1]),
            "aci_test_alpha_mean": float(np.mean(alpha_dekad[n_val_dekads:])),
            "aci_test_q_hat_final": float(q_hat_dekad[-1]),
            "aci_test_q_hat_mean": float(np.mean(q_hat_dekad[n_val_dekads:])),
            "val_2014_2016_ref": {
                "rmse": val_ref["rmse"],
                "skill_score": val_ref["skill_score"],
                "pinball_mean": val_ref["pinball_mean"],
                "raw_cov90": val_ref["raw_cov90"],
                "aci_cov90": aci_state[horizon]["val_coverage"]["aci"],
                "aci_width90": aci_state[horizon]["val_width90"]["aci"],
            },
            "test_2017_2023": overall,
            "diebold_mariano_vs_persistence": dm_res,
            "by_target_year": by_year,
            "by_target_season": by_season,
        }

        print(
            f"  TEST ({overall['n_rows']} rows) | RMSE={overall['rmse']:.4f} (Pers={overall['persistence_rmse']:.4f}) "
            f"| SS={overall['skill_score']:+.4f} (Val={val_ref['skill_score']:+.4f}) "
            f"| PB={overall['pinball_mean']:.4f} | CRPS={overall['crps_7q_trapz_05_95']:.4f}"
        )
        print(
            f"  COV90 | Raw={overall['raw_cov90']:.2%} (W={overall['raw_width90']:.3f}) "
            f"| FrozenCQR={overall['frozen_val_cqr_cov90']:.2%} (W={overall['frozen_val_cqr_width90']:.3f}) "
            f"| ACI={overall['aci_cov90']:.2%} (W={overall['aci_width90']:.3f}, ratio={overall['aci_inflation_ratio']:.2f}x) "
            f"| crossings={overall['raw_crossings']}"
        )
        print(
            f"  DM vs Pers (lag={dm_res['hac_lag']}, T={dm_res['n_dekads']}) | "
            f"stat={dm_res['dm_stat']:+.3f} | p={dm_res['p_value_two_sided']:.4e}"
        )
        print("  By target_year:")
        for yr, s in by_year.items():
            print(f"    {yr}: n={s['n_rows']:4d} | RMSE={s['rmse']:.4f} | SS={s['skill_score']:+.4f} | PB={s['pinball_mean']:.4f} | RawCov={s['raw_cov90']:.2%} | ACICov={s['aci_cov90']:.2%} | ACIW={s['aci_width90']:.3f}")
        print("  By target_season:")
        for sn, s in by_season.items():
            print(f"    {sn:<16}: n={s['n_rows']:5d} | RMSE={s['rmse']:.4f} | SS={s['skill_score']:+.4f} | PB={s['pinball_mean']:.4f} | RawCov={s['raw_cov90']:.2%} | ACICov={s['aci_cov90']:.2%} | ACIW={s['aci_width90']:.3f}")

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWROTE ONE-SHOT BLIND TEST RESULTS: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
