import pandas as pd

df = pd.read_parquet('data/processed/geo_omega/thermal_tvdi_esi_2002_2024.parquet')
neg = df[(df['lst_dtr_c'] < 0) & (df['lst_missing_pct'] <= 85)]

print(f"{len(neg)} negative DTR rows remain after 85% exclusion")
print()
print(neg[['taluka_id','year','month','dekad','lst_day_c','lst_night_c','lst_dtr_c','lst_missing_pct']].sort_values('lst_dtr_c').head(15).to_string())
print()
print("lst_missing_pct distribution of remaining negative-DTR rows:")
print(neg['lst_missing_pct'].describe())