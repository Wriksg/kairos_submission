import os
import numpy as np
import pandas as pd
import xgboost as xgb

FEATURE_PATH = "data/processed/kairos_features_2002_2024.parquet"
HORIZONS = {
    "flash_20d": ["sma_t", "sm_deficit_x_vpd"],
    "seasonal_1m": [],
    "seasonal_3m": [],
}

# Exact 5 physical driver groups from spec
DRIVER_GROUPS = {
    "soil_moisture_memory": [
        "sma_t", "sma_lag1", "sma_lag2", "sma_lag3", "sma_slope_3d", "sm_deficit_x_vpd"
    ],
    "heat_evaporative_stress": [
        "vpd_z_t", "vpd_z_lag1", "vpd_z_delta", "tmax_anom_t", "pet_anom_t"
    ],
    "rainfall_dry_spells": [
        "spi_1m", "spi_3m", "spei_1m", "spei_3m",
        "spei_1m_lag1", "spei_1m_lag2", "delta_spei_1m", "water_balance_3d",
        "dry_days_t", "max_dry_spell_t", "dry_days_3d_sum"
    ],
    "crop_canopy_health": [
        "vci_t", "vci_lag1", "delta_vci"
    ],
    "ocean_teleconnections": [
        "oni_t", "oni_lag3", "oni_delta_9d", "iod_t", "iod_lag3"
    ],
}

SAMPLE_TALUKAS = ["Taluka_0", "Taluka_1", "Taluka_2"]
SAMPLE_YEAR = 2018
SAMPLE_DEKAD = 27  # End of Sept 2018 (peak Kharif drought monitoring window)


def compute_horizon_treeshap(df_test, horizon_name, extra_drop):
    print(f"\n==================================================================")
    print(f"HORIZON: {horizon_name}")
    print(f"==================================================================")

    keys = ["taluka_id", "year", "dekad_of_year"]
    feature_cols = [c for c in df_test.columns if c not in (keys + extra_drop)]

    model_path = f"ml/artifacts/{horizon_name}/xgb_q50.ubj"
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    booster = model.get_booster()

    # Guard against silent column-name / column-order mismatch
    if booster.feature_names is not None:
        if list(booster.feature_names) != feature_cols:
            raise ValueError(
                f"Feature mismatch for {horizon_name}:\n"
                f"  model expects: {list(booster.feature_names)}\n"
                f"  script built:  {feature_cols}"
            )

    X = df_test[feature_cols]
    dmatrix = xgb.DMatrix(X, feature_names=feature_cols)

    # Native C++ TreeSHAP: shape (n_rows, n_features + 1); last col is bias/base_value
    contribs = booster.predict(dmatrix, pred_contribs=True)
    preds = booster.predict(dmatrix)

    feat_contribs = contribs[:, :-1]
    base_value = contribs[:, -1]
    all_shap_sum = feat_contribs.sum(axis=1)
    additivity_err = np.abs(all_shap_sum - (preds - base_value))

    print(f"Test rows: {len(df_test)} | Features: {len(feature_cols)}")
    print(
        f"Additivity check | max|sum(all_shap) - (pred - base)| = {additivity_err.max():.3e} | "
        f"mean = {additivity_err.mean():.3e}"
    )

    out_df = df_test[keys].copy().reset_index(drop=True)
    out_df["base_value"] = base_value
    out_df["pred_q50"] = preds

    feat_idx = {name: i for i, name in enumerate(feature_cols)}
    grouped_cols_used = set()
    abs_total_5g = np.zeros(len(df_test), dtype=np.float64)

    for gname, gcols in DRIVER_GROUPS.items():
        present = [c for c in gcols if c in feat_idx]
        grouped_cols_used.update(present)
        if present:
            idxs = [feat_idx[c] for c in present]
            g_sum = feat_contribs[:, idxs].sum(axis=1)
        else:
            g_sum = np.zeros(len(df_test), dtype=np.float64)
        out_df[f"{gname}_shap"] = g_sum
        abs_total_5g += np.abs(g_sum)

    # Explicitly track ungrouped features (e.g., dekad_sin, dekad_cos, cropland_pct, and sma_t when present)
    ungrouped = [c for c in feature_cols if c not in grouped_cols_used]
    if ungrouped:
        u_idxs = [feat_idx[c] for c in ungrouped]
        out_df["other_ungrouped_shap"] = feat_contribs[:, u_idxs].sum(axis=1)
    else:
        out_df["other_ungrouped_shap"] = 0.0
    print(f"Ungrouped features tracked separately: {ungrouped}")

    safe_denom = np.where(abs_total_5g > 0.0, abs_total_5g, 1.0)
    for gname in DRIVER_GROUPS:
        out_df[f"{gname}_pct"] = np.where(
            abs_total_5g > 0.0,
            100.0 * np.abs(out_df[f"{gname}_shap"].values) / safe_denom,
            0.0,
        )

    out_df["five_group_shap_sum"] = sum(out_df[f"{g}_shap"] for g in DRIVER_GROUPS)
    out_df["all_shap_sum"] = all_shap_sum
    out_df["additivity_err"] = additivity_err

    # Save parquet artifact
    out_path = f"ml/artifacts/{horizon_name}/treeshap_groups.parquet"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"Saved: {out_path} (shape={out_df.shape})")

    # Sample printout: 3 Talukas at Year 2018, Dekad 27
    print(f"\n--- Sample Breakdown ({SAMPLE_YEAR}, Dekad {SAMPLE_DEKAD}) ---")
    for tid in SAMPLE_TALUKAS:
        row = out_df[
            (out_df["taluka_id"] == tid)
            & (out_df["year"] == SAMPLE_YEAR)
            & (out_df["dekad_of_year"] == SAMPLE_DEKAD)
        ].iloc[0]

        print(
            f"\n  {tid} | base={row['base_value']:+.4f} | pred={row['pred_q50']:+.4f} | "
            f"(pred-base)={row['pred_q50']-row['base_value']:+.4f} | "
            f"all_shap_sum={row['all_shap_sum']:+.4f} | err={row['additivity_err']:.2e}"
        )
        pct_sum = 0.0
        for gname in DRIVER_GROUPS:
            s_val = row[f"{gname}_shap"]
            p_val = row[f"{gname}_pct"]
            pct_sum += p_val
            print(f"    {gname:<26}: signed={s_val:+.5f} | share={p_val:6.2f}%")
        print(
            f"    {'other_ungrouped':<26}: signed={row['other_ungrouped_shap']:+.5f} "
            f"(5-group pct sum={pct_sum:.2f}%)"
        )

    return out_df


def main():
    print(f"Loading features from {FEATURE_PATH}...")
    df = pd.read_parquet(FEATURE_PATH)
    df = df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    df_test = df[(df["year"] >= 2017) & (df["year"] <= 2023)].copy().reset_index(drop=True)
    print(f"Held-out 2017-2023 test panel shape: {df_test.shape}")

    for horizon_name, extra_drop in HORIZONS.items():
        compute_horizon_treeshap(df_test, horizon_name, extra_drop)


if __name__ == "__main__":
    main()
