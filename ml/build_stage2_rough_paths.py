"""Build Stage 2 feature matrix: Stage 1 (33 real features) + 6 Rust Rough Path Levy features.

Strictly reads year <= MAX_TARGET_YEAR (2016). Zero 2017+ rows loaded.
Saves frozen 1981-2013 rain standardization moments for reproducible future inference.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import kairos_physics

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    FEATURE_PATH,
    MAX_TARGET_YEAR,
    MIN_FEATURE_YEAR,
    RAW_PATH,
    TRAIN_MAX_YEAR,
)

CLIP_Z = 3.719016
OUT_FEATURE_PATH = "data/processed/kairos_features_stage2_rough_paths_le2016.parquet"
STAGE2_DIR = "ml/artifacts/stage2_rough_paths"
RAIN_STATS_PATH = os.path.join(STAGE2_DIR, "rain_stats_1981_2013.json")
RP_COLS = [
    "levy_rain_vpd_6d",
    "levy_rain_sm_6d",
    "levy_vpd_sm_6d",
    "path_length_6d",
    "levy_rain_vpd_3d",
    "levy_vpd_sm_3d",
]


def compute_rp_matrix(df: pd.DataFrame) -> np.ndarray:
    """Strictly causal trailing 6-dekad windows [t-5..t] per Taluka via Rust Rayon batch."""
    rain_wins, vpd_wins, sm_wins, out_pos = [], [], [], []
    # Map rows by original positional index so output aligns 1:1 with df
    for _tid, g in df.groupby("taluka_id", sort=False):
        idxs = g.index.to_numpy()
        r = g["rain_z_t"].to_numpy(dtype=np.float64)
        v = g["vpd_z_t"].to_numpy(dtype=np.float64)
        s = g["sma_t"].to_numpy(dtype=np.float64)
        for k in range(len(g)):
            lo = max(0, k - 5)
            rain_wins.append(r[lo : k + 1].tolist())
            vpd_wins.append(v[lo : k + 1].tolist())
            sm_wins.append(s[lo : k + 1].tolist())
            out_pos.append(int(idxs[k]))

    t0 = time.perf_counter()
    res = kairos_physics.compute_rough_path_features_batch(rain_wins, vpd_wins, sm_wins, 6, 3)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Rust compute_rough_path_features_batch: {len(rain_wins)} windows in {dt_ms:.1f} ms")

    mat = np.zeros((len(df), 6), dtype=np.float64)
    mat[out_pos] = np.asarray(res, dtype=np.float64)
    return mat


def main():
    os.makedirs(STAGE2_DIR, exist_ok=True)
    feat = pd.read_parquet(
        FEATURE_PATH,
        filters=[("year", "<=", MAX_TARGET_YEAR)],
    ).sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    raw = pd.read_parquet(
        RAW_PATH,
        columns=["taluka_id", "year", "dekad_of_year", "rain_mm"],
        filters=[("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(feat["year"].max()) <= MAX_TARGET_YEAR
    assert int(raw["year"].max()) <= MAX_TARGET_YEAR

    df = feat.merge(raw, on=["taluka_id", "year", "dekad_of_year"], how="left")
    df = df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)
    assert df["rain_mm"].isna().sum() == 0

    # Frozen 1981-2013 rain standardization moments per (taluka_id, dekad_of_year)
    base = df[(df["year"] >= 1981) & (df["year"] <= TRAIN_MAX_YEAR)]
    st = base.groupby(["taluka_id", "dekad_of_year"])["rain_mm"].agg(rain_mu="mean", rain_sigma="std").reset_index()
    st["rain_sigma"] = st["rain_sigma"].fillna(1.0).clip(lower=1.0)
    rain_stats = {
        f"{r.taluka_id}|d{int(r.dekad_of_year)}": {"mu": float(r.rain_mu), "sigma": float(r.rain_sigma)}
        for r in st.itertuples(index=False)
    }
    with open(RAIN_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(rain_stats, f)
    print(f"Saved frozen 1981-2013 rain stats: {RAIN_STATS_PATH} ({len(rain_stats)} groups)")

    df = df.merge(st, on=["taluka_id", "dekad_of_year"], how="left")
    df["rain_z_t"] = ((df["rain_mm"] - df["rain_mu"]) / df["rain_sigma"]).clip(-CLIP_Z, CLIP_Z)

    # Full <= 2016 computation
    rp_mat = compute_rp_matrix(df)
    assert np.isfinite(rp_mat).all(), "Non-finite Rough Path feature detected!"

    # Strict causality test: compute on <= 2013 alone and verify bit-identical to full <= 2016 slice
    df_13 = df[df["year"] <= TRAIN_MAX_YEAR].copy().reset_index(drop=True)
    rp_13 = compute_rp_matrix(df_13)
    mask_13 = (df["year"] <= TRAIN_MAX_YEAR).to_numpy()
    assert np.allclose(rp_mat[mask_13], rp_13, atol=0.0, rtol=0.0), "CAUSALITY FAIL in Rough Path features!"
    print("Rough Path Causal Integrity Test (<=2013 standalone vs <=2016): PASS (bit-identical)")

    for i, c in enumerate(RP_COLS):
        df[c] = rp_mat[:, i]

    # Drop temp helper columns so Stage 2 matrix = exact Stage 1 (33) + 6 RP features = 39 ML features
    drop_helpers = ["rain_mm", "rain_mu", "rain_sigma", "rain_z_t"]
    out_df = df.drop(columns=drop_helpers)
    out_df = out_df[out_df["year"] >= MIN_FEATURE_YEAR].reset_index(drop=True)
    assert int(out_df["year"].max()) <= MAX_TARGET_YEAR

    print("\n=== STAGE 2 ROUGH PATH FEATURES SUMMARY (2002-2016) ===")
    print(out_df[RP_COLS].describe().loc[["min", "50%", "99%", "max"]].round(4) if "99%" in out_df[RP_COLS].describe().index else out_df[RP_COLS].describe().loc[["min", "50%", "max"]].round(4))
    print("NaNs:", out_df[RP_COLS].isna().sum().to_dict())

    out_df.to_parquet(OUT_FEATURE_PATH, index=False)
    print(f"SAVED: {OUT_FEATURE_PATH} (shape={out_df.shape}, n_ml_features={out_df.shape[1]-3})")


if __name__ == "__main__":
    main()
