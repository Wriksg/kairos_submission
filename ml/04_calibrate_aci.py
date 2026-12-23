import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import kairos_physics

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_ARTIFACT_DIR, FEATURE_PATH, MAX_TARGET_YEAR, VAL_MIN_YEAR

TARGET_ALPHA = 0.10
GAMMA = 0.015
WINDOW_DEKADS = 36
WINDOW_OBS = WINDOW_DEKADS * 76


def load_strict_df(feature_path=FEATURE_PATH):
    df = pd.read_parquet(
        feature_path,
        filters=[("year", ">=", VAL_MIN_YEAR), ("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(df["year"].max()) <= MAX_TARGET_YEAR, f"Blind-test leak: max year {df['year'].max()}"
    return df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)


def calibrate_horizon(df_base, horizon_name, target_col, shift_steps, extra_drop, artifact_dir):
    print(f"\n--- Calibrating Closed-Loop Signed CQR-ACI [mq_vec_d3] (<= {MAX_TARGET_YEAR}): {horizon_name} ---")
    df = df_base.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df["target"] = df.groupby("taluka_id")[target_col].shift(-shift_steps)
    df["target_year"] = df.groupby("taluka_id")["year"].shift(-shift_steps)
    df = df[df["target"].notna() & df["target_year"].notna() & (df["target_year"] <= MAX_TARGET_YEAR)].copy()
    df = df.sort_values(["year", "dekad_of_year", "taluka_id"]).reset_index(drop=True)
    assert int(df["target_year"].max()) <= MAX_TARGET_YEAR

    exclude = ["taluka_id", "year", "dekad_of_year", "target", "target_year"] + extra_drop
    features = [c for c in df.columns if c not in exclude]

    model = xgb.XGBRegressor(); model.load_model(os.path.join(artifact_dir, horizon_name, "xgb_mq.ubj"))
    preds = model.predict(df[features])
    assert preds.ndim == 2 and preds.shape[1] == 7, f"Expected (N,7), got {preds.shape}"
    q05, q95 = preds[:, 0], preds[:, -1]
    y = df["target"].to_numpy(dtype=np.float64)

    e_signed = np.maximum(q05 - y, y - q95)
    dekad_sizes = df.groupby(["year", "dekad_of_year"], sort=True).size().to_numpy().astype(int).tolist()

    alpha_dekad, q_hat_dekad = kairos_physics.run_aci_dekadal_closed_loop(
        e_signed.tolist(), dekad_sizes, TARGET_ALPHA, GAMMA, WINDOW_OBS
    )
    q_hat_row = np.repeat(np.asarray(q_hat_dekad, dtype=np.float64), dekad_sizes)

    static_covered = e_signed <= 0.0
    aci_covered = e_signed <= q_hat_row
    static_width = q95 - q05
    aci_width = (q95 + q_hat_row) - (q05 - q_hat_row)

    state = {
        "mode": "global_dekadal_closed_loop_signed_cqr_mq_vec_val_only",
        "stream_order": "(year, dekad_of_year, taluka_id)",
        "val_years": [VAL_MIN_YEAR, MAX_TARGET_YEAR],
        "max_target_year": MAX_TARGET_YEAR,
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
        "calib_signed_e_q90_2014_2016": float(np.quantile(e_signed, 1.0 - TARGET_ALPHA)),
        "val_coverage": {
            "static": float(np.mean(static_covered)),
            "aci": float(np.mean(aci_covered)),
        },
        "val_width90": {
            "static": float(np.mean(static_width)),
            "aci": float(np.mean(aci_width)),
            "inflation_ratio": float(np.mean(aci_width) / np.mean(static_width)),
        },
        "last_10_alphas": [float(a) for a in alpha_dekad[-10:]],
        "last_10_q_hats": [float(q) for q in q_hat_dekad[-10:]],
    }

    print(
        f"  Stream: ({df['year'].iloc[0]}-d{df['dekad_of_year'].iloc[0]}) -> ({df['year'].iloc[-1]}-d{df['dekad_of_year'].iloc[-1]}) | "
        f"n_dekads={len(dekad_sizes)} | n_obs={len(df)}"
    )
    print(f"  VAL (2014-2016) | Cov90 Static: {state['val_coverage']['static']:.2%} | ACI: {state['val_coverage']['aci']:.2%}")
    print(f"  VAL (2014-2016) | Width90 Static: {state['val_width90']['static']:.4f} | ACI: {state['val_width90']['aci']:.4f} (ratio={state['val_width90']['inflation_ratio']:.3f}x)")
    print(f"  alpha: mean={state['alpha_mean']:.4f} final={state['alpha_final']:.4f} | q_hat_final={state['q_hat_final']:+.4f} | calib_e_q90={state['calib_signed_e_q90_2014_2016']:+.4f}")
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=FEATURE_PATH)
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()

    df = load_strict_df(args.feature_path)
    print(f"Loaded strictly {int(df['year'].min())}..{int(df['year'].max())} (rows={len(df)}, MAX_TARGET_YEAR={MAX_TARGET_YEAR})")
    aci_state = {
        "flash_20d": calibrate_horizon(df, "flash_20d", "sma_t", 2, ["sma_t", "sm_deficit_x_vpd"], args.artifact_dir),
        "seasonal_1m": calibrate_horizon(df, "seasonal_1m", "spei_3m", 3, [], args.artifact_dir),
        "seasonal_3m": calibrate_horizon(df, "seasonal_3m", "spei_3m", 9, [], args.artifact_dir),
    }
    os.makedirs(args.artifact_dir, exist_ok=True)
    out_path = os.path.join(args.artifact_dir, "aci_state.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(aci_state, f, indent=2)
    print(f"\nSaved ACI state to {out_path}")


if __name__ == "__main__":
    main()
