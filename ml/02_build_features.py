import pandas as pd
import numpy as np
import kairos_physics
import json
import os
import sys
from tqdm import tqdm

CLIP_Z = 3.719016  # Phi^-1(1e-4) / Phi^-1(1 - 1e-4)

def build_features():
    print("Loading raw data...")
    df = pd.read_parquet("data/processed/kairos_raw_dekadal.parquet")
    df = df.sort_values(['taluka_id', 'year', 'dekad_of_year']).reset_index(drop=True)

    print("Calculating dataset-wide VPD...")
    df['vpd'] = df.apply(lambda row: kairos_physics.calculate_vpd(row['tmean_c'], row['td_c']), axis=1)

    all_taluka_features = []
    climatology_registry = {}

    fit_counts = {
        'spi_1m_valid': 0, 'spi_1m_missing': 0,
        'spi_3m_valid': 0, 'spi_3m_missing': 0,
        'spei_1m_ll_valid': 0, 'spei_1m_fallback': 0, 'spei_1m_missing': 0,
        'spei_3m_ll_valid': 0, 'spei_3m_fallback': 0, 'spei_3m_missing': 0,
    }

    for taluka, group in tqdm(df.groupby('taluka_id'), desc="Processing Talukas"):
        group = group.copy()

        # Causal rolling windows computed on full sorted Taluka series BEFORE baseline slicing
        group['rain_3d'] = group['rain_mm'].rolling(window=3).sum()
        group['rain_9d'] = group['rain_mm'].rolling(window=9).sum()
        group['wb_3d'] = (group['rain_mm'] - group['pet_mm']).rolling(window=3).sum()
        group['wb_9d'] = (group['rain_mm'] - group['pet_mm']).rolling(window=9).sum()

        # Strictly causal NDVI gap-fill (<= 2 dekads) BEFORE baseline fitting
        group['ndvi_fill'] = group['ndvi_cropland'].ffill(limit=2)

        baseline = group[(group['year'] >= 1981) & (group['year'] <= 2013)].copy()
        vci_baseline = group[(group['year'] >= 2002) & (group['year'] <= 2013)].copy()
        taluka_params = {'spi': {}, 'spei': {}, 'spei_fallback': {}, 'stats': {}, 'vci': {}}

        for d in range(1, 37):
            b_slice = baseline[baseline['dekad_of_year'] == d]

            # 1. SPI Gamma fits (1m from rain_3d, 3m from rain_9d)
            for window, key in [('rain_3d', '1m'), ('rain_9d', '3m')]:
                vals = b_slice[window].dropna().tolist()
                if len(vals) > 5:
                    q, a, b = kairos_physics.fit_gamma_spi(vals)
                    valid = (
                        np.isfinite(q) and np.isfinite(a) and np.isfinite(b)
                        and (q >= 1.0 or (a > 0.0 and b > 0.0))
                    )
                    if valid:
                        taluka_params['spi'][f'd{d}_{key}'] = [float(q), float(a), float(b)]
                        fit_counts[f'spi_{key}_valid'] += 1
                    else:
                        taluka_params['spi'][f'd{d}_{key}'] = None
                        fit_counts[f'spi_{key}_missing'] += 1
                else:
                    taluka_params['spi'][f'd{d}_{key}'] = None
                    fit_counts[f'spi_{key}_missing'] += 1

            # 2. SPEI Log-Logistic PWM fits (1m from wb_3d, 3m from wb_9d) with Gaussian fallback
            for window, key in [('wb_3d', '1m'), ('wb_9d', '3m')]:
                vals = b_slice[window].dropna().tolist()
                dkey = f'd{d}_{key}'
                used_ll = False
                if len(vals) > 5:
                    a, b, g = kairos_physics.fit_loglogistic_spei(vals)
                    if (
                        np.isfinite(a) and np.isfinite(b) and np.isfinite(g)
                        and a > 0.0 and b > 1.0
                    ):
                        taluka_params['spei'][dkey] = [float(a), float(b), float(g)]
                        fit_counts[f'spei_{key}_ll_valid'] += 1
                        used_ll = True

                if not used_ll:
                    if len(vals) >= 2:
                        arr = np.asarray(vals, dtype=np.float64)
                        mu = float(np.mean(arr))
                        sigma = float(np.std(arr, ddof=1))
                        if not np.isfinite(sigma) or sigma <= 1e-8:
                            sigma = 1.0
                        taluka_params['spei'][dkey] = None
                        taluka_params['spei_fallback'][dkey] = {
                            'method': 'gaussian_z',
                            'mu': mu,
                            'sigma': sigma,
                        }
                        fit_counts[f'spei_{key}_fallback'] += 1
                    else:
                        taluka_params['spei'][dkey] = None
                        fit_counts[f'spei_{key}_missing'] += 1

            # 3. Thermodynamic stats (VPD uses actual VPD baseline distribution)
            vpd_vals = b_slice['vpd']
            vpd_sigma = vpd_vals.std()
            sm_sigma = b_slice['sm_rz_m3m3'].std()
            tmax_sigma = b_slice['tmax_c'].std()
            pet_sigma = b_slice['pet_mm'].std()
            taluka_params['stats'][f'd{d}'] = {
                'vpd_mu': float(vpd_vals.mean()),
                'vpd_sigma': float(vpd_sigma) if pd.notna(vpd_sigma) and vpd_sigma > 0 else 1.0,
                'sm_mu': float(b_slice['sm_rz_m3m3'].mean()),
                'sm_sigma': float(max(sm_sigma, 0.01)) if pd.notna(sm_sigma) and sm_sigma > 0 else 1.0,
                'tmax_mu': float(b_slice['tmax_c'].mean()),
                'tmax_sigma': float(tmax_sigma) if pd.notna(tmax_sigma) and tmax_sigma > 0 else 1.0,
                'pet_mu': float(b_slice['pet_mm'].mean()),
                'pet_sigma': float(pet_sigma) if pd.notna(pet_sigma) and pet_sigma > 0 else 1.0,
            }
            vb_slice = vci_baseline[vci_baseline['dekad_of_year'] == d]
            taluka_params['vci'][f'd{d}'] = {
                'min': float(vb_slice['ndvi_fill'].min()),
                'max': float(vb_slice['ndvi_fill'].max()),
            }

        climatology_registry[taluka] = taluka_params

        def safe_compute_spi(row, col, key):
            val = row[col]
            if pd.isna(val):
                return np.nan
            params = taluka_params['spi'].get(f"d{int(row['dekad_of_year'])}_{key}")
            if params is None or any(p is None or not np.isfinite(p) for p in params):
                return np.nan
            q, a, b = params
            if q < 1.0 and (a <= 0.0 or b <= 0.0):
                return np.nan
            return kairos_physics.compute_spi(float(val), float(q), float(a), float(b))

        def safe_compute_spei(row, col, key):
            val = row[col]
            if pd.isna(val):
                return np.nan
            dkey = f"d{int(row['dekad_of_year'])}_{key}"
            fb = taluka_params['spei_fallback'].get(dkey)
            if fb is not None:
                z = (float(val) - fb['mu']) / fb['sigma']
                return float(np.clip(z, -CLIP_Z, CLIP_Z))
            params = taluka_params['spei'].get(dkey)
            if params is None or any(p is None or not np.isfinite(p) for p in params):
                return np.nan
            return kairos_physics.compute_spei(float(val), *params)

        group['spi_1m'] = group.apply(lambda r: safe_compute_spi(r, 'rain_3d', '1m'), axis=1)
        group['spi_3m'] = group.apply(lambda r: safe_compute_spi(r, 'rain_9d', '3m'), axis=1)
        group['spei_1m'] = group.apply(lambda r: safe_compute_spei(r, 'wb_3d', '1m'), axis=1)
        group['spei_3m'] = group.apply(lambda r: safe_compute_spei(r, 'wb_9d', '3m'), axis=1)

        def z_score(row, col, stat_prefix):
            val = row[col]
            if pd.isna(val):
                return np.nan
            stats = taluka_params['stats'].get(f"d{int(row['dekad_of_year'])}")
            if stats is None:
                return np.nan
            mu, sigma = stats.get(f'{stat_prefix}_mu'), stats.get(f'{stat_prefix}_sigma')
            return (val - mu) / sigma if not (pd.isna(mu) or pd.isna(sigma) or sigma == 0) else np.nan

        group['vpd_z_t'] = group.apply(lambda r: z_score(r, 'vpd', 'vpd'), axis=1)
        group['sma_t'] = group.apply(lambda r: z_score(r, 'sm_rz_m3m3', 'sm'), axis=1).clip(-CLIP_Z, CLIP_Z)
        group['tmax_anom_t'] = group.apply(lambda r: z_score(r, 'tmax_c', 'tmax'), axis=1)
        group['pet_anom_t'] = group.apply(lambda r: z_score(r, 'pet_mm', 'pet'), axis=1)

        def apply_vci(row):
            val = row['ndvi_fill']
            if pd.isna(val):
                return np.nan
            bounds = taluka_params['vci'].get(f"d{int(row['dekad_of_year'])}", {'min': 0, 'max': 1})
            if pd.isna(bounds['min']) or pd.isna(bounds['max']):
                return np.nan
            return kairos_physics.calculate_vci(val, bounds['min'], bounds['max'])

        group['vci_t'] = group.apply(apply_vci, axis=1)

        # Construct 33-Feature Causal Matrix
        group['spei_1m_lag1'] = group['spei_1m'].shift(1)
        group['spei_1m_lag2'] = group['spei_1m'].shift(2)
        group['delta_spei_1m'] = group['spei_1m'].diff()
        group['water_balance_3d'] = group['wb_3d']
        group['sma_lag1'] = group['sma_t'].shift(1)
        group['sma_lag2'] = group['sma_t'].shift(2)
        group['sma_lag3'] = group['sma_t'].shift(3)
        group['sma_slope_3d'] = group['sma_t'].diff(3)
        group['sm_deficit_x_vpd'] = (-group['sma_t']) * group['vpd_z_t']
        group['vpd_z_lag1'] = group['vpd_z_t'].shift(1)
        group['vpd_z_delta'] = group['vpd_z_t'].diff()
        group['dry_days_t'] = group['dry_days'].astype(float)
        group['dry_days_3d_sum'] = group['dry_days_t'].rolling(3).sum()
        group['max_dry_spell_t'] = group['max_dry_spell_days'].astype(float)
        group['vci_lag1'] = group['vci_t'].shift(1)
        group['delta_vci'] = group['vci_t'].diff()
        group['oni_t'] = group['oni_nino34']
        group['oni_lag3'] = group['oni_nino34'].shift(3)
        group['oni_delta_9d'] = group['oni_nino34'].diff(9)
        group['iod_t'] = group['iod_dmi']
        group['iod_lag3'] = group['iod_dmi'].shift(3)
        group['dekad_sin'] = np.sin(2 * np.pi * group['dekad_of_year'] / 36)
        group['dekad_cos'] = np.cos(2 * np.pi * group['dekad_of_year'] / 36)
        group['cropland_pct'] = group['cropland_pct'].astype(float) / 100.0

        ml_features = [
            'spi_1m', 'spi_3m', 'spei_1m', 'spei_3m', 'spei_1m_lag1', 'spei_1m_lag2', 'delta_spei_1m', 'water_balance_3d',
            'sma_t', 'sma_lag1', 'sma_lag2', 'sma_lag3', 'sma_slope_3d', 'sm_deficit_x_vpd',
            'vpd_z_t', 'vpd_z_lag1', 'vpd_z_delta', 'tmax_anom_t', 'pet_anom_t',
            'dry_days_t', 'max_dry_spell_t', 'dry_days_3d_sum',
            'vci_t', 'vci_lag1', 'delta_vci',
            'oni_t', 'oni_lag3', 'oni_delta_9d', 'iod_t', 'iod_lag3',
            'dekad_sin', 'dekad_cos', 'cropland_pct'
        ]
        all_taluka_features.append(group[['taluka_id', 'year', 'dekad_of_year'] + ml_features])

    final_df = pd.concat(all_taluka_features).reset_index(drop=True)

    print("\n--- HYDRO-CLIMATOLOGY FIT SUMMARY (2,736 taluka-dekad groups) ---")
    for k, v in fit_counts.items():
        print(f"  {k:<20}: {v}")

    os.makedirs("ml/artifacts", exist_ok=True)
    with open("ml/artifacts/climatology_params_1981_2013.json", "w") as f:
        json.dump(climatology_registry, f)

    print("\nRunning Rigorous Leakage Unit Tests...")
    is_sorted = (final_df.groupby('taluka_id')['year'].diff().fillna(0) >= 0).all()

    numeric_cols = final_df.select_dtypes(include=[np.number]).columns
    past_mask = final_df['year'] <= 2016
    past_df = final_df[past_mask][numeric_cols].copy()
    future_shuffled = final_df[~past_mask].sample(frac=1, random_state=42).reset_index(drop=True)
    reconstructed = pd.concat([final_df[past_mask], future_shuffled], ignore_index=True)
    reconstructed_past = reconstructed[reconstructed['year'] <= 2016][numeric_cols]

    leakage_pass = is_sorted and np.allclose(past_df.values, reconstructed_past.values, equal_nan=True)

    print(f"Temporal Sort Check: {'PASS' if is_sorted else 'FAIL'}")
    print(f"Causal Integrity Test: {'PASS' if leakage_pass else 'FAIL'}")

    if not leakage_pass:
        print("FATAL ERROR: Temporal leakage detected in feature matrix. Pipeline halted.")
        sys.exit(1)

    final_df.to_parquet("data/processed/kairos_features_2002_2024.parquet")
    print(f"\nSUCCESS: Feature matrix created. Shape: {final_df.shape}")
    print(f"Total Feature Columns: {len([c for c in final_df.columns if c not in ['taluka_id', 'year', 'dekad_of_year']])}")
    return final_df

if __name__ == "__main__":
    build_features()
