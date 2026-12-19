import numpy as np
import pandas as pd

def generate_fake_data():
    print("Generating physically valid, high-variance coupled hydro-climatological data...")
    rng = np.random.default_rng(42)

    talukas = [f"Taluka_{i}" for i in range(76)]
    years = range(1981, 2025)
    dekads = range(1, 37)
    all_data = []

    for tid in talukas:
        bias_rain = rng.uniform(0.7, 1.3)
        bias_sm = rng.uniform(0.9, 1.1)
        sm_t, oni_t, iod_t = 0.3, 0.0, 0.0

        for y in years:
            for d in dekads:
                # 1. Seasonal zero-inflated monsoon rainfall
                p_rain = 0.15 + 0.65 * np.exp(-((d - 21) ** 2) / (2 * 4 ** 2))
                rain = 0.0
                if rng.random() < p_rain:
                    seasonal_mean = 8.0 * np.exp(-((d - 21) ** 2) / (2 * 6 ** 2)) + 2.0
                    rain = rng.gamma(2.0, seasonal_mean / 2.0) * bias_rain

                # 2. Temperature, strictly valid dewpoint (td_c <= tmean_c - 0.5), non-negative PET
                t_mean = 25.0 + 5.0 * np.sin(2.0 * np.pi * (d - 10) / 36.0) + rng.normal(0.0, 5.0)
                dewpoint_depression = float(np.clip(rng.normal(7.0, 3.0), 0.5, 25.0))
                td_mean = t_mean - dewpoint_depression
                pet = max(0.1, 2.0 + 0.1 * (t_mean - 20.0) + rng.normal(0.0, 1.5))

                # 3. Soil moisture bucket model with causal persistence
                sm_t = np.clip(sm_t + (rain * 0.008) - (pet * 0.005), 0.1, 0.5) * bias_sm
                sm_t = float(np.clip(sm_t, 0.1, 0.5))

                # 4. NDVI responding to soil moisture
                ndvi = float(np.clip(0.2 + 0.4 * (sm_t - 0.1) / 0.4 + rng.normal(0.0, 0.08), 0.1, 0.9))

                # 5. AR(1) ocean teleconnections
                oni_t = 0.7 * oni_t + rng.normal(0.0, 0.3)
                iod_t = 0.6 * iod_t + rng.normal(0.0, 0.4)

                all_data.append({
                    "taluka_id": tid,
                    "year": y,
                    "dekad_of_year": d,
                    "rain_mm": rain,
                    "tmean_c": t_mean,
                    "td_c": td_mean,
                    "pet_mm": pet,
                    "sm_rz_m3m3": sm_t,
                    "ndvi_cropland": ndvi,
                    "oni_nino34": oni_t,
                    "iod_dmi": iod_t,
                })

    df = pd.DataFrame(all_data)
    df.to_parquet("kairos_raw_dekadal.parquet")
    print(f"Successfully created physically valid kairos_raw_dekadal.parquet (shape={df.shape})")

if __name__ == "__main__":
    generate_fake_data()
