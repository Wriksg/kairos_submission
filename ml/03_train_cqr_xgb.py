import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

FEATURE_PATH = "data/processed/kairos_features_2002_2024.parquet"
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

def train_quantile_ensemble(df, target_col, target_year_col, feature_cols, horizon_name, persistence_col):
    print(f"\n--- Training Horizon: {horizon_name} (target={target_col}, n_features={len(feature_cols)}) ---")

    train_df = df[(df['year'] <= 2013) & df[target_year_col].notna() & (df[target_year_col] <= 2013)].copy()
    val_df = df[(df['year'] >= 2014) & (df['year'] <= 2016) & df[target_year_col].notna() & (df[target_year_col] <= 2016)].copy()
    test_df = df[(df['year'] >= 2017) & (df['year'] <= 2023)].copy()

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    print(f"Train size: {len(X_train)} | Val size: {len(X_val)} | Test size: {len(X_test)}")

    artifact_dir = f"ml/artifacts/{horizon_name}"
    os.makedirs(artifact_dir, exist_ok=True)

    test_preds = np.zeros((len(X_test), len(QUANTILES)))
    for i, q in enumerate(QUANTILES):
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
            early_stopping_rounds=30,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        model_path = f"{artifact_dir}/xgb_q{int(q*100):02d}.ubj"
        model.save_model(model_path)
        test_preds[:, i] = model.predict(X_test)
        print(f"  q={q:.2f} -> saved {model_path}")

    # Enforce monotonicity row-wise
    test_preds_sorted = np.sort(test_preds, axis=1)
    y_pred_median = test_preds_sorted[:, 3]  # q=0.50

    rmse_kairos = float(np.sqrt(mean_squared_error(y_test, y_pred_median)))
    y_persistence = test_df[persistence_col]
    rmse_persistence = float(np.sqrt(mean_squared_error(y_test, y_persistence)))
    skill_score = 1.0 - (rmse_kairos / rmse_persistence) if rmse_persistence > 0 else float('nan')

    print(f"  {horizon_name} | KAIROS RMSE: {rmse_kairos:.4f} | Persistence RMSE: {rmse_persistence:.4f} | Skill Score: {skill_score:.4f}")
    return rmse_kairos, rmse_persistence, skill_score

def main():
    print(f"Loading feature matrix from {FEATURE_PATH}...")
    df = pd.read_parquet(FEATURE_PATH)
    df = df.sort_values(['taluka_id', 'year', 'dekad_of_year']).reset_index(drop=True)
    df = df[df['year'] >= 2002].copy()

    # Define ALL targets upfront so every target is strictly excluded from ALL feature sets
    df['target_flash'] = df.groupby('taluka_id')['sma_t'].shift(-2)
    df['target_seasonal_1m'] = df.groupby('taluka_id')['spei_3m'].shift(-3)
    df['target_seasonal'] = df.groupby('taluka_id')['spei_3m'].shift(-9)
    df['target_flash_year'] = df.groupby('taluka_id')['year'].shift(-2)
    df['target_seasonal_1m_year'] = df.groupby('taluka_id')['year'].shift(-3)
    df['target_seasonal_year'] = df.groupby('taluka_id')['year'].shift(-9)

    keys = ['taluka_id', 'year', 'dekad_of_year']
    targets = [
        'target_flash', 'target_seasonal_1m', 'target_seasonal',
        'target_flash_year', 'target_seasonal_1m_year', 'target_seasonal_year',
    ]

    # Horizon 1: Flash Drought (t + 2 dekads)
    flash_features = [c for c in df.columns if c not in (keys + targets + ['sma_t', 'sm_deficit_x_vpd'])]
    flash_res = train_quantile_ensemble(
        df.dropna(subset=['target_flash']),
        'target_flash', 'target_flash_year', flash_features, 'flash_20d', 'sma_t'
    )

    # Horizon 2: Seasonal 1-Month (spei_3m at t + 3 dekads)
    s1m_features = [c for c in df.columns if c not in (keys + targets)]
    s1m_res = train_quantile_ensemble(
        df.dropna(subset=['target_seasonal_1m']),
        'target_seasonal_1m', 'target_seasonal_1m_year', s1m_features, 'seasonal_1m', 'spei_3m'
    )

    # Horizon 3: Seasonal 3-Month (spei_3m at t + 9 dekads)
    s3m_features = [c for c in df.columns if c not in (keys + targets)]
    s3m_res = train_quantile_ensemble(
        df.dropna(subset=['target_seasonal']),
        'target_seasonal', 'target_seasonal_year', s3m_features, 'seasonal_3m', 'spei_3m'
    )

    print("\n============================================================")
    print("FINAL VALIDATION (Held-Out Test Set 2017-2023)")
    print("============================================================")
    for name, (rk, rp, ss) in [('flash_20d', flash_res), ('seasonal_1m', s1m_res), ('seasonal_3m', s3m_res)]:
        print(f"  {name:<12} | KAIROS RMSE: {rk:.4f} | Persistence RMSE: {rp:.4f} | SS: {ss:.4f}")

if __name__ == "__main__":
    main()
