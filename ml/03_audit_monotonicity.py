import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DEFAULT_ARTIFACT_DIR, FEATURE_PATH, MAX_TARGET_YEAR, QUANTILES, VAL_MIN_YEAR


def load_strict_df(feature_path=FEATURE_PATH):
    df = pd.read_parquet(
        feature_path,
        filters=[("year", ">=", VAL_MIN_YEAR), ("year", "<=", MAX_TARGET_YEAR)],
    )
    assert int(df["year"].max()) <= MAX_TARGET_YEAR, f"Blind-test leak: max year {df['year'].max()}"
    return df.sort_values(["taluka_id", "year", "dekad_of_year"]).reset_index(drop=True)


def audit_horizon(df, horizon_name, artifact_dir):
    if "flash" in horizon_name:
        features = [c for c in df.columns if c not in ["taluka_id", "year", "dekad_of_year", "sma_t", "sm_deficit_x_vpd"]]
    else:
        features = [c for c in df.columns if c not in ["taluka_id", "year", "dekad_of_year"]]

    model = xgb.XGBRegressor(); model.load_model(os.path.join(artifact_dir, horizon_name, "xgb_mq.ubj"))
    raw_preds = model.predict(df[features])
    assert raw_preds.ndim == 2 and raw_preds.shape[1] == len(QUANTILES)

    diffs = np.diff(raw_preds, axis=1)
    crossings = int((diffs < 0).any(axis=1).sum())
    print(f"  {horizon_name:<12} | rows={len(df)} | raw_crossings={crossings} ({crossings/len(df):.2%}) | min_adjacent_gap={diffs.min():+.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=FEATURE_PATH)
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args()

    df = load_strict_df(args.feature_path)
    print(f"Full VAL Monotonicity Audit [mq_vec_d3] ({int(df['year'].min())}..{int(df['year'].max())}, MAX_TARGET_YEAR={MAX_TARGET_YEAR}):")
    for h in ["flash_20d", "seasonal_1m", "seasonal_3m"]:
        audit_horizon(df, h, args.artifact_dir)


if __name__ == "__main__":
    main()
