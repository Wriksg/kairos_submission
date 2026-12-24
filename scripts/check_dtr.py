import pandas as pd

df = pd.read_parquet('data/processed/geo_omega/thermal_tvdi_esi_2002_2024.parquet')
neg = df[df['lst_dtr_c'] < 0]
total_nonnull = df['lst_dtr_c'].notna().sum()

print(f"{len(neg)} negative DTR rows out of {total_nonnull} non-null ({100*len(neg)/total_nonnull:.2f}%)")
print()
print(neg[['taluka_id','year','month','dekad','lst_day_c','lst_night_c','lst_dtr_c','lst_missing_pct']].sort_values('lst_dtr_c').head(10).to_string())
print()
print("Month distribution of negative DTR rows:")
print(neg['month'].value_counts().sort_index())