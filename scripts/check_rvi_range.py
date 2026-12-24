import rasterio
import numpy as np

path = 'data/raw/part8_overlays/part8_overlay_2017_08_dekad1_cloudblind-0000000000-0000013568.tif'

with rasterio.open(path) as src:
    rvi = src.read(2)
    valid = rvi[~np.isnan(rvi)]
    
    in_physical_range = valid[(valid >= 0) & (valid <= 2)]
    out_of_range = valid[(valid < 0) | (valid > 2)]
    
    print(f"Total valid pixels: {len(valid)}")
    print(f"Physically plausible (0-2): {len(in_physical_range)} ({100*len(in_physical_range)/len(valid):.2f}%)")
    print(f"Out of range (division blowup): {len(out_of_range)} ({100*len(out_of_range)/len(valid):.2f}%)")
    print(f"Out-of-range sample values: {sorted(out_of_range)[:5]} ... {sorted(out_of_range)[-5:]}")