import pandas as pd
import numpy as np
import os

def generate_fake_data():
    print("Generating high-variance coupled hydro-climatological data...")
    talukas = [f"Taluka_{i}" for i in range(76)]
    years = range(1981, 2025)
    dekads = range(1, 37)
    all_data = []
    for tid in talukas:
        bias_rain = np.random.uniform(0.7, 1.3)
        bias_sm = np.random.uniform(0.9, 1.1)
        sm_t, oni_t, iod_t = 0.3, 0.0, 0.0
        for y in years:
            for d in dekads:
                p_rain = 0.15 + 0.65 * np.exp(-((d - 21)**2) / (2 * 4**2))
                rain = 0.0
                if np.random.random() < p_rain:
                    seasonal_mean = 8.0 * np.exp(-((d - 21)**2) / (2 * 6**2)) + 2.0
                    rain = np.random.gamma(2, seasonal_mean/2) * bias_rain
                # INCREASED NOISE: sigma=5.0 for temp, 3.0 for dewpoint
                t_mean = 25 + 5 * np.sin(2 * np.pi * (d - 10) / 36) + np.random.normal(0, 5.0)
                td_mean = t_mean - 7 + np.random.normal(0, 3.0)
                pet = 2.0 + 0.1 * (t_mean - 20) + np.random.normal(0, 1.5)
                sm_t = np.clip(sm_t + (rain * 0.008) - (pet * 0.005), 0.1, 0.5) * bias_sm
                sm_t = np.clip(sm_t, 0.1, 0.5)
                ndvi = np.clip(0.2 + 0.4 * (sm_t - 0.1)/0.4 + np.random.normal(0, 0.08), 0.1, 0.9)
                oni_t = 0.7 * oni_t + np.random.randn() * 0.3
                iod_t = 0.6 * iod_t + np.random.randn() * 0.4
                all_data.append({"taluka_id": tid, "year": y, "dekad_of_year": d, "rain_mm": rain, "tmean_c": t_mean, "td_c": td_mean, "pet_mm": pet, "sm_rz_m3m3": sm_t, "ndvi_cropland": ndvi, "oni_nino34": oni_t, "iod_dmi": iod_t})
    df = pd.DataFrame(all_data)
    df.to_parquet("kairos_raw_dekadal.parquet")
    print("Successfully created high-variance coupled kairos_raw_dekadal.parquet")

if __name__ == "__main__":
    generate_fake_data()
