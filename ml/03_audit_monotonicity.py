import pandas as pd
import numpy as np
import xgboost as xgb
import os

def audit_horizon(horizon_name):
    print(f"\n--- Monotonicity Audit: {horizon_name} ---")
    df = pd.read_parquet("kairos_features_2002_2024.parquet")
    df = df[(df['year'] >= 2017) & (df['year'] <= 2023)].copy()
    
    # Determine features
    if 'flash' in horizon_name:
        features = [c for c in df.columns if c not in ['taluka_id', 'year', 'dekad_of_year', 'sma_t', 'sm_deficit_x_vpd']]
    else:
        features = [c for c in df.columns if c not in ['taluka_id', 'year', 'dekad_of_year']]
    
    quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    sample_rows = df.sample(5).reset_index(drop=True)
    raw_preds = np.zeros((5, len(quantiles)))
    
    for i, q in enumerate(quantiles):
        model = xgb.XGBRegressor()
        model.load_model(f"ml/artifacts/{horizon_name}/xgb_q{int(q*100):02d}.ubj")
        raw_preds[:, i] = model.predict(sample_rows[features])
    
    sorted_preds = np.sort(raw_preds, axis=1)
    
    print(f"{'Row':<6} | {'Raw Quantiles (q05 -> q95)':<60} | {'Sorted Quantiles'}")
    print("-" * 130)
    for i in range(5):
        raw_str = " ".join([f"{x: .3f}" for x in raw_preds[i]])
        sort_str = " ".join([f"{x: .3f}" for x in sorted_preds[i]])
        print(f"{i:<6} | {raw_str:<60} | {sort_str}")

if __name__ == "__main__":
    audit_horizon("flash_20d")
    audit_horizon("seasonal_3m")
