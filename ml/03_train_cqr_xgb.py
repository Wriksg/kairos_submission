import pandas as pd
import numpy as np
import xgboost as xgb
import os
from sklearn.metrics import mean_squared_error
from tqdm import tqdm

def train_quantile_ensemble(df, target_col, feature_cols, horizon_name):
    print(f"\n--- Training Horizon: {horizon_name} ---")
    
    train_df = df[df['year'] <= 2013].copy()
    val_df = df[(df['year'] >= 2014) & (df['year'] <= 2016)].copy()
    test_df = df[(df['year'] >= 2017) & (df['year'] <= 2023)].copy()
    
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]
    
    quantiles = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    test_preds = np.zeros((len(X_test), len(quantiles)))
    
    artifact_dir = f"ml/artifacts/{horizon_name}"
    os.makedirs(artifact_dir, exist_ok=True)
    
    for i, q in enumerate(quantiles):
        print(f"Fitting Quantile {q}...", end=" ")
        model = xgb.XGBRegressor(
            objective='reg:quantileerror',
            quantile_alpha=q,
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=30
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        model.save_model(f"{artifact_dir}/xgb_q{int(q*100):02d}.ubj")
        test_preds[:, i] = model.predict(X_test)
        print("Done.")
    
    test_preds_sorted = np.sort(test_preds, axis=1)
    y_pred_median = test_preds_sorted[:, 3]
    rmse_kairos = np.sqrt(mean_squared_error(y_test, y_pred_median))
    
    persistence_col = 'sma_t' if horizon_name == 'flash_20d' else 'spei_3m'
    y_persistence = test_df[persistence_col] if persistence_col in test_df.columns else                     test_df[target_col].shift(1).fillna(method='bfill')
    
    rmse_persistence = np.sqrt(mean_squared_error(y_test, y_persistence))
    return rmse_kairos, rmse_persistence

def main():
    print("Loading feature matrix...")
    df = pd.read_parquet("kairos_features_2002_2024.parquet")
    df = df[df['year'] >= 2002].copy()
    
    # Define all target columns first to ensure they can be excluded from all feature sets
    df['target_flash'] = df.groupby('taluka_id')['sma_t'].shift(-2)
    df['target_seasonal'] = df.groupby('taluka_id')['spei_3m'].shift(-9)
    
    targets = ['target_flash', 'target_seasonal']
    keys = ['taluka_id', 'year', 'dekad_of_year']
    
    # --- Horizon 1: Flash Drought (20d) ---
    # Explicitly exclude ALL targets and the current SMA to prevent leakage
    flash_features = [c for c in df.columns if c not in (keys + targets + ['sma_t', 'sm_deficit_x_vpd'])]
    flash_df = df.dropna(subset=['target_flash'])
    rmse_k_f, rmse_p_f = train_quantile_ensemble(flash_df, 'target_flash', flash_features, 'flash_20d')
    
    # --- Horizon 2: Seasonal Outlook (3m) ---
    # Explicitly exclude ALL targets
    seasonal_features = [c for c in df.columns if c not in (keys + targets)]
    seasonal_df = df.dropna(subset=['target_seasonal'])
    rmse_k_s, rmse_p_s = train_quantile_ensemble(seasonal_df, 'target_seasonal', seasonal_features, 'seasonal_3m')
    
    print("\n" + "="*30)
    print(f"FINAL VALIDATION\nFLASH RMSE: {rmse_k_f:.4f} vs Pers: {rmse_p_f:.4f}\nSEASONAL RMSE: {rmse_k_s:.4f} vs Pers: {rmse_p_s:.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
