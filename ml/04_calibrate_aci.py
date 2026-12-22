import json
import os
import numpy as np
import pandas as pd
import xgboost as xgb
import kairos_physics

FEATURE_PATH = "data/processed/kairos_features_2002_2024.parquet"
ACI_STATE_PATH = "ml/artifacts/aci_state.json"
TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76


def calibrate_horizon(df_base, horizon_name, target_col, shift_steps, extra_drop):
    print(f"\n--- Calibrating Closed-Loop Signed CQR-ACI: {horizon_name} ---")
    df = df_base.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df["target"] = df.groupby("taluka_id")[target_col].shift(-shift_steps)
    df["target_year"] = df.groupby("taluka_id")["year"].shift(-shift_steps)
    # Prevent 2016 val/calib rows from pulling targets from 2017+
    bleed_mask = (df["year"] <= 2016) & (df["target_year"].isna() | (df["target_year"] > 2016))
    df.loc[bleed_mask, "target"] = np.nan
    df = df[(df["year"] >= 2014) & (df["year"] <= 2023)].dropna(subset=["target"]).copy()
    df = df.sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)

    exclude = ["taluka_id", "year", "dekad_of_year", "target", "target_year"] + extra_drop
    features = [c for c in df.columns if c not in exclude]

    m05 = xgb.XGBRegressor(); m05.load_model(f"ml/artifacts/{horizon_name}/xgb_q05.ubj")
    m95 = xgb.XGBRegressor(); m95.load_model(f"ml/artifacts/{horizon_name}/xgb_q95.ubj")

    q05 = m05.predict(df[features])
    q95 = m95.predict(df[features])
    y = df["target"].values

    e_signed = np.maximum(q05 - y, y - q95)
    dekad_sizes = df.groupby(["year", "dekad_of_year"], sort=True).size().values.astype(int).tolist()

    alpha_dekad, q_hat_dekad = kairos_physics.run_aci_dekadal_closed_loop(
        e_signed.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
    )
    q_hat_row = np.repeat(np.asarray(q_hat_dekad, dtype=np.float64), dekad_sizes)

    static_covered = e_signed <= 0.0
    aci_covered = e_signed <= q_hat_row

    res = pd.DataFrame({"year": df["year"].values, "static": static_covered, "aci": aci_covered})
    calib_mask = (df["year"].values <= 2016) & (df["target_year"].values <= 2016)
    test_mask = df["year"].values >= 2017
    d18 = res[res["year"] == 2018]
    w20 = res[res["year"].isin([2020, 2021])]

    state = {
        "mode": "global_dekadal_closed_loop_signed_cqr",
        "stream_order": "(year, dekad_of_year, taluka_id)",
        "target_alpha": TARGET_ALPHA,
        "gamma": GAMMA,
        "window_dekads": WINDOW_DEKADS,
        "n_dekads": int(len(dekad_sizes)),
        "n_obs": int(len(df)),
        "alpha_initial": float(alpha_dekad[0]),
        "alpha_final": float(alpha_dekad[-1]),
        "alpha_mean": float(np.mean(alpha_dekad)),
        "alpha_min": float(np.min(alpha_dekad)),
        "alpha_max": float(np.max(alpha_dekad)),
        "q_hat_final": float(q_hat_dekad[-1]),
        "q_hat_mean": float(np.mean(q_hat_dekad)),
        "calib_signed_e_q90_2014_2016": float(np.quantile(e_signed[calib_mask], 1.0 - TARGET_ALPHA)),
        "coverage": {
            "overall_static": float(res["static"].mean()),
            "overall_aci": float(res["aci"].mean()),
            "test_2017_2023_static": float(res.loc[test_mask, "static"].mean()),
            "test_2017_2023_aci": float(res.loc[test_mask, "aci"].mean()),
            "drought_2018_static": float(d18["static"].mean()),
            "drought_2018_aci": float(d18["aci"].mean()),
            "wet_2020_21_static": float(w20["static"].mean()),
            "wet_2020_21_aci": float(w20["aci"].mean()),
        },
        "last_10_alphas": [float(a) for a in alpha_dekad[-10:]],
        "last_10_q_hats": [float(q) for q in q_hat_dekad[-10:]],
    }

    cov = state["coverage"]
    print(f"  Stream: ({df['year'].iloc[0]}-d{df['dekad_of_year'].iloc[0]}) -> ({df['year'].iloc[-1]}-d{df['dekad_of_year'].iloc[-1]}) | n_dekads={len(dekad_sizes)}")
    print(f"  Overall (2014-2023) -> Static: {cov['overall_static']:.2%} | ACI: {cov['overall_aci']:.2%}")
    print(f"  Test    (2017-2023) -> Static: {cov['test_2017_2023_static']:.2%} | ACI: {cov['test_2017_2023_aci']:.2%}")
    print(f"  2018 Drought        -> Static: {cov['drought_2018_static']:.2%} | ACI: {cov['drought_2018_aci']:.2%}")
    print(f"  2020-21 Wet         -> Static: {cov['wet_2020_21_static']:.2%} | ACI: {cov['wet_2020_21_aci']:.2%}")
    print(f"  alpha: mean={state['alpha_mean']:.4f} final={state['alpha_final']:.4f} | q_hat_final={state['q_hat_final']:+.4f} | calib_e_q90={state['calib_signed_e_q90_2014_2016']:+.4f}")
    return state


def main():
    df = pd.read_parquet(FEATURE_PATH)
    aci_state = {
        "flash_20d": calibrate_horizon(df, "flash_20d", "sma_t", 2, ["sma_t", "sm_deficit_x_vpd"]),
        "seasonal_1m": calibrate_horizon(df, "seasonal_1m", "spei_3m", 3, []),
        "seasonal_3m": calibrate_horizon(df, "seasonal_3m", "spei_3m", 9, []),
    }
    os.makedirs("ml/artifacts", exist_ok=True)
    with open(ACI_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(aci_state, f, indent=2)
    print(f"\nSaved updated ACI state to {ACI_STATE_PATH}")


if __name__ == "__main__":
    main()
