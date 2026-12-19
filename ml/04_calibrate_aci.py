import pandas as pd
import numpy as np
import xgboost as xgb
import kairos_physics
import os

def get_coverage_metrics(y_true, q05, q95, alpha_seq):
    """
    Computes coverage for both Static (fixed alpha=0.1) and ACI (adaptive alpha_t).
    """
    # 1. Static Coverage: Fixed [q05, q95]
    static_covered = (y_true >= q05) & (y_true <= q95)
    
    # 2. ACI Coverage: 
    # A point i is covered if E_i <= Quantile(E_{1...i-1}, 1 - alpha_t)
    # Since we use a pre-calculated q05/q95 for the baseline, 
    # we evaluate the adaptive a-level coverage based on the e_scores.
    e_scores = np.maximum(np.maximum(q05 - y_true, 0), np.maximum(y_true - q95, 0))
    
    aci_covered = []
    # We need a small warmup for the quantile calculation
    for i in range(len(e_scores)):
        if i < 10: # Warmup
            aci_covered.append(static_covered[i])
            continue
        
        # Current alpha from Rust ACI sequence
        alpha_t = alpha_seq[i]
        # Quantile of previous errors
        prev_errors = e_scores[:i]
        # The ACI coverage threshold: the (1 - alpha_t) quantile
        threshold = np.quantile(prev_errors, 1.0 - alpha_t)
        
        aci_covered.append(e_scores[i] <= threshold)
        
    return static_covered, np.array(aci_covered)

def calibrate_horizon(horizon_name):
    print(f"\n--- Calibrating ACI for {horizon_name} ---")
    df = pd.read_parquet("kairos_features_2002_2024.parquet")
    df = df[df['year'] >= 2014].copy()
    
    if 'flash' in horizon_name:
        df['target'] = df.groupby('taluka_id')['sma_t'].shift(-2)
        features = [c for c in df.columns if c not in ['taluka_id', 'year', 'dekad_of_year', 'target', 'sma_t', 'sm_deficit_x_vpd']]
    else:
        df['target'] = df.groupby('taluka_id')['spei_3m'].shift(-9)
        features = [c for c in df.columns if c not in ['taluka_id', 'year', 'dekad_of_year', 'target']]
        
    df = df.dropna(subset=['target']).reset_index(drop=True)
    
    m05 = xgb.XGBRegressor(); m05.load_model(f"ml/artifacts/{horizon_name}/xgb_q05.ubj")
    m95 = xgb.XGBRegressor(); m95.load_model(f"ml/artifacts/{horizon_name}/xgb_q95.ubj")
    
    q05 = m05.predict(df[features])
    q95 = m95.predict(df[features])
    y = df['target'].values
    
    # Non-conformity scores for Rust
    e_scores = np.maximum(np.maximum(q05 - y, 0), np.maximum(y - q95, 0))
    
    # Run Rust ACI to get alpha sequence
    alpha_seq = kairos_physics.run_aci(e_scores.tolist(), 0.10, 0.015)
    
    # Calculate coverages
    static_cov, aci_cov = get_coverage_metrics(y, q05, q95, alpha_seq)
    
    # Create results dataframe for easy filtering
    res = pd.DataFrame({
        'year': df['year'],
        'static': static_cov,
        'aci': aci_cov
    })
    
    print(f"Overall Static Coverage: {res['static'].mean():.4f}")
    print(f"Overall ACI Coverage:    {res['aci'].mean():.4f}")
    
    # Regime Analysis
    for label, year_filter in [("2018 Drought", lambda x: x == 2018), 
                               ("2020-21 Wet", lambda x: x.isin([2020, 2021]))]:
        regime = res[year_filter(res['year'])]
        print(f"{label} -> Static: {regime['static'].mean():.4f} | ACI: {regime['aci'].mean():.4f}")

if __name__ == "__main__":
    calibrate_horizon("flash_20d")
    calibrate_horizon("seasonal_3m")
