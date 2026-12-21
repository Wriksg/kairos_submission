"""
PROJECT KAIROS - Check status of MODIS export tasks (v2 - widened window fix)
Script: 18_check_modis_tasks.py
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
modis_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_modis_v2_")]

print(f"Total MODIS v2 tasks found: {len(modis_tasks)}")

status_counts = {}
for t in modis_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {status.get('description')} -- {status.get('error_message', 'no message')}")

print("Status breakdown:", status_counts)
print(f"\nCompleted: {status_counts.get('COMPLETED', 0)}")
print(f"Failed: {status_counts.get('FAILED', 0)}")