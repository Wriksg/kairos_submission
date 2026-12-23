"""
KAIROS-GEO-Omega — Pillar 1 (Calibration input 1/2 monitoring)
Script: 32_check_layer1_tasks.py

Checks status of the kairos_era5_layer1_* export tasks dispatched by
31_era5_layer1_calibration_export.py.
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
layer1_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_era5_layer1_")]

print(f"Total ERA5 layer1 calibration tasks found: {len(layer1_tasks)}")

status_counts = {}
for t in layer1_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {status.get('description')} -- {status.get('error_message', 'no message')}")

print("Status breakdown:", status_counts)
print(f"\nCompleted: {status_counts.get('COMPLETED', 0)}")
print(f"Failed: {status_counts.get('FAILED', 0)}")