import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DEFAULT_ARTIFACT_DIR,
    FEATURE_PATH,
    MAX_TARGET_YEAR,
    MIN_FEATURE_YEAR,
    QUANTILES,
    TRAIN_MAX_YEAR,
    VAL_MIN_YEAR,
)


def pinball_loss(y_true, y_pred, alpha):
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def eval_split(df_split, preds_raw, y_col, persistence_col):
    y_true = df_split[y_col].to_numpy(dtype=np.float64)
    crossings = int((np.diff(preds_raw, axis=1) < 0).any(axis=1).sum())
    preds_sorted = np.sort(preds_raw, axis=1)
    y_med = preds_sorted[:, 3]
    y_pers = df_split[persistence_col].to_numpy(dtype=np.float64)

    pb = {f"q{int(q*100):02d}": pinball_loss(y_true, preds_sorted[:, i], q) for i, q in enumerate(QUANTILES)}
    rmse = float(np.sqrt(mean_squared_error(y_true, y_med)))
    rmse_pers = float(np.sqrt(mean_squared_error(y_true, y_pers)))
    ss = float(1.0 - rmse / rmse_pers) if rmse_pers > 0 else float("nan")
    q05, q95 = preds_sorted[:, 0], preds_sorted[:, -1]
    return {
        "n_rows": int(len(df_split)),
        "rmse": rmse,
        "persistence_rmse": rmse_pers,
        "skill_score": ss,
        "pinball_mean": float(np.mean(list(pb.values()))),
        "pinball_by_q": pb,
        "raw_cov90": float(np.mean((y_true >= q05) & (y_true <= q95))),
        "raw_width90": float(np.mean(q95 - q05)),
        "raw_crossings": crossings,
        "raw_crossing_pct": float(crossings / len(df_split)) if len(df_split) else 0.0,
    }


def train_horizon_mq_vec(df, target_col, target_year_col, feature_cols, horizon_name, persistence_col, artifact_root):
    print(f"\n--- Training Horizon [mq_vec_d3]: {horizon_name} (target={target_col}, n_features={len(feature_cols)}) ---")
    train_df = df[(df["year"] <= TRAIN_MAX_YEAR) & df[target_year_col].notna() & (df[target_year_col] <= TRAIN_MAX_YEAR)].copy()
    val_df = df[(df["year"] >= VAL_MIN_YEAR) & (df["year"] <= MAX_TARGET_YEAR) & df[target_year_col].notna() & (df[target_year_col] <= MAX_TARGET_YEAR)].copy()
    assert int(train_df[target_year_col].max()) <= TRAIN_MAX_YEAR
    assert int(val_df[target_year_col].max()) <= MAX_TARGET_YEAR

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    print(f"Train: {len(X_train)} (max_ty={int(train_df[target_year_col].max())}) | Val: {len(X_val)} (max_ty={int(val_df[target_year_col].max())})")

    artifact_dir = os.path.join(artifact_root, horizon_name)
    os.makedirs(artifact_dir, exist_ok=True)

    model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=QUANTILES,
        tree_method="hist",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=50,
        reg_alpha=3.0,
        reg_lambda=25.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=30,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    model_path = os.path.join(artifact_dir, "xgb_mq.ubj")
    model.save_model(model_path)

    best_it = int(getattr(model, "best_iteration", -1))
    tr_preds = model.predict(X_train)
    va_preds = model.predict(X_val)
    tr_m = eval_split(train_df, tr_preds, target_col, persistence_col)
    va_m = eval_split(val_df, va_preds, target_col, persistence_col)

    print(f"  saved {model_path} | best_iter={best_it}")
    for split_name, m in [("TRAIN", tr_m), ("VAL  ", va_m)]:
        print(
            f"  {split_name} | RMSE={m['rmse']:.4f} | Pers={m['persistence_rmse']:.4f} | SS={m['skill_score']:+.4f} "
            f"| Pinball={m['pinball_mean']:.4f} | RawCov90={m['raw_cov90']:.2%} | Width90={m['raw_width90']:.4f} | rawX={m['raw_crossing_pct']:.2%}"
        )
    return {
        "mode": "mq_vec_d3",
        "model_path": model_path,
        "best_iter": best_it,
        "n_features": len(feature_cols),
        "features": feature_cols,
        "train": tr_m,
        "val": va_m,
    }


def load_strict_df(feature_path=FEATURE_PATH):
    df = pd.read_parquet(
        feature_path,
        filters=[("year", ">=", MIN_FEATURE_YEAR), ("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(df["year"].max()) <= MAX_TARGET_YEAR, f"Blind-test leak: max year {df['year'].max()}"
    return df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=FEATURE_PATH)
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()

    print(f"Loading {args.feature_path} with pushdown {MIN_FEATURE_YEAR}..{MAX_TARGET_YEAR} (MAX_TARGET_YEAR={MAX_TARGET_YEAR})...")
    df = load_strict_df(args.feature_path)
    print(f"Loaded shape={df.shape} | years={int(df['year'].min())}..{int(df['year'].max())} | n_talukas={df['taluka_id'].nunique()}")

    df["target_flash"] = df.groupby("taluka_id")["sma_t"].shift(-2)
    df["target_seasonal_1m"] = df.groupby("taluka_id")["spei_3m"].shift(-3)
    df["target_seasonal"] = df.groupby("taluka_id")["spei_3m"].shift(-9)
    df["target_flash_year"] = df.groupby("taluka_id")["year"].shift(-2)
    df["target_seasonal_1m_year"] = df.groupby("taluka_id")["year"].shift(-3)
    df["target_seasonal_year"] = df.groupby("taluka_id")["year"].shift(-9)

    keys = ["taluka_id", "year", "dekad_of_year"]
    targets = [
        "target_flash", "target_seasonal_1m", "target_seasonal",
        "target_flash_year", "target_seasonal_1m_year", "target_seasonal_year",
    ]

    metrics = {
        "mode": "mq_vec_d3",
        "xgboost_version": xgb.__version__,
        "feature_path": args.feature_path,
        "artifact_dir": args.artifact_dir,
        "train_years": [MIN_FEATURE_YEAR, TRAIN_MAX_YEAR],
        "val_years": [VAL_MIN_YEAR, MAX_TARGET_YEAR],
        "max_target_year": MAX_TARGET_YEAR,
        "hyperparams": {
            "n_estimators": 500, "learning_rate": 0.03, "max_depth": 3,
            "subsample": 0.7, "colsample_bytree": 0.7, "min_child_weight": 50,
            "reg_alpha": 3.0, "reg_lambda": 25.0, "early_stopping_rounds": 30,
            "random_state": 42, "tree_method": "hist",
        },
        "horizons": {},
    }

    flash_features = [c for c in df.columns if c not in (keys + targets + ["sma_t", "sm_deficit_x_vpd"])]
    metrics["horizons"]["flash_20d"] = train_horizon_mq_vec(
        df.dropna(subset=["target_flash"]), "target_flash", "target_flash_year", flash_features, "flash_20d", "sma_t", args.artifact_dir
    )

    s1m_features = [c for c in df.columns if c not in (keys + targets)]
    metrics["horizons"]["seasonal_1m"] = train_horizon_mq_vec(
        df.dropna(subset=["target_seasonal_1m"]), "target_seasonal_1m", "target_seasonal_1m_year", s1m_features, "seasonal_1m", "spei_3m", args.artifact_dir
    )

    s3m_features = [c for c in df.columns if c not in (keys + targets)]
    metrics["horizons"]["seasonal_3m"] = train_horizon_mq_vec(
        df.dropna(subset=["target_seasonal"]), "target_seasonal", "target_seasonal_year", s3m_features, "seasonal_3m", "spei_3m", args.artifact_dir
    )

    os.makedirs(args.artifact_dir, exist_ok=True)
    out_json = os.path.join(args.artifact_dir, "metrics_le2016.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics: {out_json}")


if __name__ == "__main__":
    main()
