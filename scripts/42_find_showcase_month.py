"""
Script 42: Scan for best Part 8 showcase month
Finds dekads where MODIS is cloud-blinded (high lst_missing_pct) AND
Sentinel-1 SAR has a valid (non-NaN) retrieval, across all 5 showcase
talukas simultaneously — this is the actual "SAR sees through clouds"
moment Part 8 needs to demonstrate.
"""

import pandas as pd

TALUKAS = ['MH_BID_02', 'MH_DHA_02', 'MH_DHA_05', 'MH_LAT_02', 'MH_LAT_06']

sar = pd.read_parquet('data/processed/geo_omega/sar_wcm_soil_moisture_2015_2024.parquet')
tvdi = pd.read_parquet('data/processed/geo_omega/thermal_tvdi_esi_2002_2024.parquet')

sar = sar[sar['taluka_id'].isin(TALUKAS)]
tvdi = tvdi[tvdi['taluka_id'].isin(TALUKAS)]

merged = pd.merge(
    sar, tvdi,
    on=['taluka_id', 'year', 'month', 'dekad'],
    how='inner',
    suffixes=('_sar', '_tvdi')
)

# A taluka "qualifies" for a dekad if SAR is valid AND MODIS is meaningfully cloud-blinded
merged['sar_valid'] = merged['sar_sm_inv'].notna()
merged['cloud_blinded'] = merged['lst_missing_pct'] > 50  # threshold: majority-cloud dekad
merged['qualifies'] = merged['sar_valid'] & merged['cloud_blinded']

# Aggregate per dekad: how many of the 5 talukas qualify?
summary = (
    merged.groupby(['year', 'month', 'dekad'])
    .agg(
        n_qualifying=('qualifies', 'sum'),
        n_sar_valid=('sar_valid', 'sum'),
        n_cloud_blinded=('cloud_blinded', 'sum'),
        avg_missing_pct=('lst_missing_pct', 'mean'),
    )
    .reset_index()
    .sort_values(['n_qualifying', 'n_cloud_blinded'], ascending=False)
)

print("Top 15 candidate dekads (most talukas qualifying: SAR valid + cloud-blinded):\n")
print(summary.head(15).to_string(index=False))

print("\n\nFull detail for the single best dekad:")
best = summary.iloc[0]
detail = merged[
    (merged['year'] == best['year']) &
    (merged['month'] == best['month']) &
    (merged['dekad'] == best['dekad'])
][['taluka_id', 'sar_sm_inv', 'sar_sm_inv_outlier_flag', 'low_confidence_fit',
   'lst_missing_pct', 'tvdi']]
print(detail.to_string(index=False))