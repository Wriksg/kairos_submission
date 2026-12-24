"""
Script: check_overlay_tif_provenance.py

Confirms whether a downloaded Part 8 overlay GeoTIFF is the PRE-FIX or
POST-FIX export, by inspecting embedded metadata (GDAL tags, TIFF tags,
and Earth Engine's own export timestamp if present) rather than trusting
GEE's task list descriptions, which are not unique and can't distinguish
between two dispatches of the same window.

Also re-derives the RVI physical-range check inline, so one run tells
you both "which export is this" and "is it actually broken."
"""

import rasterio
import numpy as np
import sys
from datetime import datetime, timezone

path = sys.argv[1] if len(sys.argv) > 1 else \
    'data/raw/part8_overlays/part8_overlay_2017_08_dekad1_cloudblind-0000000000-0000013568.tif'

with rasterio.open(path) as src:
    print(f"File: {path}\n")

    print("=== Embedded Metadata (all tags) ===")
    tags = src.tags()
    if tags:
        for k, v in tags.items():
            print(f"  {k}: {v}")
    else:
        print("  (no top-level tags found)")

    print("\n=== Per-band tags ===")
    for i in range(1, src.count + 1):
        band_tags = src.tags(i)
        desc = src.descriptions[i - 1]
        print(f"  Band {i} ({desc}): {band_tags if band_tags else '(none)'}")

    print("\n=== Filesystem timestamps (download/copy time, NOT export time) ===")
    import os
    stat = os.stat(path)
    print(f"  Created (local):  {datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc)}")
    print(f"  Modified (local):  {datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)}")
    print("  NOTE: these reflect when the file was downloaded/copied to this")
    print("  machine, not necessarily when the GEE export task ran. GEE's own")
    print("  GeoTIFF exports often do NOT embed a creation-time tag by default,")
    print("  so if nothing useful showed up above, this is not a hard proof —")
    print("  see the physical-range check below for a reliable proxy instead.")

    print("\n=== Physical-range fingerprint check (reliable proxy) ===")
    rvi = src.read(2)
    valid = rvi[~np.isnan(rvi)]
    if len(valid) == 0:
        print("  No valid RVI pixels found.")
    else:
        in_range = valid[(valid >= 0) & (valid <= 2)]
        out_range = valid[(valid < 0) | (valid > 2)]
        pct_out = 100 * len(out_range) / len(valid)
        print(f"  Valid pixels: {len(valid)}")
        print(f"  In physical range (0-2): {len(in_range)} ({100-pct_out:.2f}%)")
        print(f"  Out of range: {len(out_range)} ({pct_out:.2f}%)")

        if pct_out > 50:
            print("\n  >>> VERDICT: This is almost certainly the PRE-FIX export.")
            print("  >>> ~99% out-of-range was the exact signature of the dB-not-")
            print("  >>> converted-to-linear bug documented in script 43's fix notes.")
            print("  >>> DO NOT use this file for Map 2 / any downstream figure.")
        elif pct_out < 5:
            print("\n  >>> VERDICT: This looks like the POST-FIX export.")
            print("  >>> RVI values are physically plausible. Safe to use for Map 2.")
        else:
            print("\n  >>> VERDICT: Ambiguous — moderate out-of-range fraction.")
            print("  >>> Investigate further before trusting this file.")