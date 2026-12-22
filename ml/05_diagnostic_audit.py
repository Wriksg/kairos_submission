import pandas as pd
import numpy as np
import xgboost as xgb
import os

def audit():
    # --- PART A: Feature Importance ---
    print("\n--- [1] FEATURE IMPORTANCE (Flash 20d q50) ---")
    model = xgb.XGBRegressor()
    model.load_model("ml/artifacts/flash_20d/xgb_q50.ubj")
    
    # Get gain-based importance (most representative of predictive power)
    importance = model.get_booster().get_score(importance_type='gain')
    
    # Map indices back to names
    # We need the feature names the model was trained on
    df = pd.read_parquet("kairos_features_2002_2024.parquet")
    all_cols = df.columns.tolist()
    # Reconstruct the flash_features list used in training
    flash_features = [c for c in all_cols if c not in 
                      ['taluka_id', 'year', 'dekad_of_year', 'target_flash', 'target_seasonal', 'sma_t', 'sm_deficit_x_vpd']]
    
    # XGBoost sometimes names features 'f0', 'f1' etc. if not provided in a DataFrame
    # But since we trained with a DF, it should have names. If not, we map index.
    feat_imp = []
    for name, val in importance.items():
        # Handle cases where name is 'f0', 'f1'...
        if name.startswith('f'):
            idx = int(name[1:])
            actual_name = flash_features[idx] if idx < len(flash_features) else name
        else:
            actual_name = name
        feat_imp.append((actual_name, val))
    
    # Sort by importance descending
    feat_imp.sort(key=lambda x: x[1], reverse=True)
    for name, val in feat_imp[:10]:
        print(f"{name:<20} | Gain: {val:.4f}")

    # --- PART B: Target Distribution Audit ---
    print("\n--- [2] TARGET DISTRIBUTION (target_flash) ---")
    df = pd.read_parquet("kairos_features_2002_2024.parquet")
    # Reconstruct the target exactly as in training
    df['target_flash'] = df.groupby('taluka_id')['sma_t'].shift(-2)
    target = df['target_flash'].dropna()
    
    print(f"Mean: {target.mean():.4f}")
    print(f"Std:  {target.std():.4f}")
    print(f"Min:  {target.min():.4f}")
    print(f"Max:  {target.max():.4f}")
    
    print("\nDecile Distribution:")
    deciles = np.linspace(0, 1, 11)
    for i in range(10):
        low = np.quantile(target, deciles[i])
        high = np.quantile(target, deciles[i+1])
        count = len(target[(target >= low) & (target <= high)])
        print(f"Decile {i+1} [{low:.4f} to {high:.4f}]: {count} samples")

if __name__ == "__main__":
    audit()
