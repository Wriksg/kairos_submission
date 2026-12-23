import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_ARTIFACT_DIR, FEATURE_PATH, MAX_TARGET_YEAR, VAL_MIN_YEAR

HORIZONS = {
    "flash_20d": ["sma_t", "sm_deficit_x_vpd"],
    "seasonal_1m": [],
    "seasonal_3m": [],
}

DRIVER_GROUPS = {
    "soil_moisture_memory": ["sma_t", "sma_lag1", "sma_lag2", "sma_lag3", "sma_slope_3d", "sm_deficit_x_vpd"],
    "heat_evaporative_stress": ["vpd_z_t", "vpd_z_lag1", "vpd_z_delta", "tmax_anom_t", "pet_anom_t"],
    "rainfall_dry_spells": [
        "spi_1m", "spi_3m", "spei_1m", "spei_3m",
        "spei_1m_lag1", "spei_1m_lag2", "delta_spei_1m", "water_balance_3d",
        "dry_days_t", "max_dry_spell_t", "dry_days_3d_sum",
    ],
    "crop_canopy_health": ["vci_t", "vci_lag1", "delta_vci"],
    "ocean_teleconnections": ["oni_t", "oni_lag3", "oni_delta_9d", "iod_t", "iod_lag3"],
}

SAMPLE_TALUKAS = ["MH_LAT_06", "MH_BID_03", "MH_BID_01"]
SAMPLE_YEAR = 2015
SAMPLE_DEKAD = 20


def load_strict_df(feature_path=FEATURE_PATH):
    df = pd.read_parquet(
        feature_path,
        filters=[("year", ">=", VAL_MIN_YEAR), ("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(df["year"].max()) <= MAX_TARGET_YEAR, f"Blind-test leak: max year {df['year'].max()}"
    return df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)


def compute_horizon_treeshap(df_val, horizon_name, extra_drop, artifact_dir):
    keys = ["taluka_id", "year", "dekad_of_year"]
    feature_cols = [c for c in df_val.columns if c not in (keys + extra_drop)]

    model_path = os.path.join(artifact_dir, horizon_name, "xgb_q50.ubj")
    model = xgb.XGBRegressor(); model.load_model(model_path)
    booster = model.get_booster()
    if booster.feature_names is not None and list(booster.feature_names) != feature_cols:
        raise ValueError(f"Feature mismatch for {horizon_name}: model={list(booster.feature_names)} vs script={feature_cols}")

    dmatrix = xgb.DMatrix(df_val[feature_cols], feature_names=feature_cols)
    contribs = booster.predict(dmatrix, pred_contribs=True)
    preds = booster.predict(dmatrix)

    feat_contribs, base_value = contribs[:, :-1], contribs[:, -1]
    all_shap_sum = feat_contribs.sum(axis=1)
    additivity_err = np.abs(all_shap_sum - (preds - base_value))

    out_df = df_val[keys].copy().reset_index(drop=True)
    out_df["base_value"] = base_value
    out_df["pred_q50"] = preds

    feat_idx = {name: i for i, name in enumerate(feature_cols)}
    used = set()
    abs_total_5g = np.zeros(len(df_val), dtype=np.float64)
    for gname, gcols in DRIVER_GROUPS.items():
        present = [c for c in gcols if c in feat_idx]
        used.update(present)
        g_sum = feat_contribs[:, [feat_idx[c] for c in present]].sum(axis=1) if present else np.zeros(len(df_val))
        out_df[f"{gname}_shap"] = g_sum
        abs_total_5g += np.abs(g_sum)

    ungrouped = [c for c in feature_cols if c not in used]
    out_df["other_ungrouped_shap"] = feat_contribs[:, [feat_idx[c] for c in ungrouped]].sum(axis=1) if ungrouped else 0.0
    safe_denom = np.where(abs_total_5g > 0.0, abs_total_5g, 1.0)
    for gname in DRIVER_GROUPS:
        out_df[f"{gname}_pct"] = np.where(abs_total_5g > 0.0, 100.0 * np.abs(out_df[f"{gname}_shap"].values) / safe_denom, 0.0)
    out_df["five_group_shap_sum"] = sum(out_df[f"{g}_shap"] for g in DRIVER_GROUPS)
    out_df["all_shap_sum"] = all_shap_sum
    out_df["additivity_err"] = additivity_err

    out_path = os.path.join(artifact_dir, horizon_name, "treeshap_groups_val_2014_2016.parquet")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"  {horizon_name}: saved {out_path} (rows={len(out_df)}, max_err={additivity_err.max():.2e})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=FEATURE_PATH)
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()

    df_val = load_strict_df(args.feature_path)
    print(f"Loaded strictly {int(df_val['year'].min())}..{int(df_val['year'].max())} (rows={len(df_val)}, MAX_TARGET_YEAR={MAX_TARGET_YEAR})")
    for h, extra_drop in HORIZONS.items():
        compute_horizon_treeshap(df_val, h, extra_drop, args.artifact_dir)


if __name__ == "__main__":
    main()
