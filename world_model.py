import pandas as pd
import numpy as np
import xgboost as xgb
import kairos_physics
import json
import time

CLIP_Z = 3.719016

class KairosWorldModel:
    def __init__(self, raw_path="kairos_raw_dekadal.parquet", feature_path="kairos_features_2002_2024.parquet"):
        self.raw_df = pd.read_parquet(raw_path)
        self.feature_df = pd.read_parquet(feature_path)
        with open("ml/artifacts/climatology_params_1981_2013.json", "r") as f:
            self.climatology = json.load(f)
        self.models = {}
        self._load_models()
        all_cols = self.feature_df.columns.tolist()
        self.flash_feature_cols = [c for c in all_cols if c not in
                                   ['taluka_id', 'year', 'dekad_of_year', 'target_flash', 'target_seasonal', 'sma_t', 'sm_deficit_x_vpd']]

    def _load_models(self):
        for horizon in ['flash_20d', 'seasonal_3m']:
            self.models[horizon] = {}
            for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]:
                m = xgb.XGBRegressor()
                m.load_model(f"ml/artifacts/{horizon}/xgb_q{int(q*100):02d}.ubj")
                self.models[horizon][q] = m

    def simulate_shock(self, rain_delta=0.0, temp_delta=0.0):
        current_raw = self.raw_df[self.raw_df['year'] == 2023].groupby('taluka_id').last().reset_index()
        current_features = self.feature_df[self.feature_df['year'] == 2023].groupby('taluka_id').last().reset_index()
        current_raw = current_raw.set_index('taluka_id').reindex(current_features['taluka_id']).reset_index()

        res = kairos_physics.rollout_soil_water_mc(
            np.ascontiguousarray(current_raw['rain_mm'].values, dtype=np.float64),
            np.ascontiguousarray(current_raw['tmean_c'].values, dtype=np.float64),
            np.ascontiguousarray(current_raw['td_c'].values, dtype=np.float64),
            np.ascontiguousarray(current_raw['pet_mm'].values, dtype=np.float64),
            np.ascontiguousarray(current_raw['sm_rz_m3m3'].values, dtype=np.float64),
            rain_delta,
            temp_delta,
            500
        )

        sm_medians = res[:, 0]
        vpd_medians = res[:, 3]

        print("\n--- PRE-SHOCK BASELINE (First 5 Talukas) ---")
        for i in range(5):
            tid = current_features.iloc[i]['taluka_id']
            print(f"{tid:<15} | SMA: {current_features.iloc[i]['sma_t']:<10.4f} | VPD_Z: {current_features.iloc[i]['vpd_z_t']:<10.4f} | Deficit: {current_features.iloc[i]['sm_deficit_x_vpd']:<10.4f}")

        updated_rows = []
        for idx, row in current_features.iterrows():
            tid = row['taluka_id']
            d = int(row['dekad_of_year'])
            dkey = f'd{d}_1m'
            sma_new = sm_medians[idx]
            stats = self.climatology[tid]['stats'].get(f'd{d}', {'vpd_mu': 0, 'vpd_sigma': 1})
            vpd_z_new = (vpd_medians[idx] - stats['vpd_mu']) / stats['vpd_sigma']
            deficit_new = (-sma_new) * vpd_z_new

            fb = self.climatology[tid].get('spei_fallback', {}).get(dkey)
            if fb is not None:
                spei_new = float(np.clip((0.0 - fb['mu']) / fb['sigma'], -CLIP_Z, CLIP_Z))
            else:
                spei_params = self.climatology[tid]['spei'].get(dkey)
                spei_new = kairos_physics.compute_spei(0.0, *spei_params) if spei_params is not None else np.nan

            new_row = row.to_dict()
            new_row['sma_t'] = sma_new
            new_row['vpd_z_t'] = vpd_z_new
            new_row['sm_deficit_x_vpd'] = deficit_new
            new_row['spei_1m'] = spei_new
            updated_rows.append(new_row)

        sim_df = pd.DataFrame(updated_rows)

        print("\n--- POST-SHOCK UPDATED VALUES (First 5 Talukas) ---")
        for i in range(5):
            tid = sim_df.iloc[i]['taluka_id']
            print(f"{tid:<15} | SMA: {sim_df.iloc[i]['sma_t']:<10.4f} | VPD_Z: {sim_df.iloc[i]['vpd_z_t']:<10.4f} | Deficit: {sim_df.iloc[i]['sm_deficit_x_vpd']:<10.4f}")

        m50 = self.models['flash_20d'][0.50]
        X = sim_df[self.flash_feature_cols]
        preds = m50.predict(X)
        return preds

if __name__ == "__main__":
    wm = KairosWorldModel()
    preds = wm.simulate_shock(rain_delta=-30.0, temp_delta=2.0)
    print("\nFinal Predictions (First 5):", preds[:5])
