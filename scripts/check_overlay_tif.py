import rasterio
import numpy as np

path = 'data/raw/part8_overlays/part8_overlay_2017_08_dekad1_cloudblind-0000000000-0000013568.tif'

with rasterio.open(path) as src:
    print("Bands:", src.count)
    print("Band descriptions:", src.descriptions)
    print("Shape:", src.shape)
    print("CRS:", src.crs)
    print("Bounds:", src.bounds)
    print("Dtype:", src.dtypes)
    print()

    for i in range(1, src.count + 1):
        band = src.read(i)
        valid = band[~np.isnan(band)]
        print(f"Band {i} ({src.descriptions[i-1]}):")
        if len(valid) > 0:
            print(f"  min={valid.min():.4f}, max={valid.max():.4f}, "
                  f"mean={valid.mean():.4f}, valid_pixels={len(valid)}/{band.size}")
        else:
            print("  No valid (non-NaN) pixels")
        print()