"""
KAIROS-GEO-Omega — Pillar 2 (Part 2/2 monitoring)
Script: 29_check_lst_tasks.py

Checks status of the kairos_lst_v1_* export tasks dispatched by
28_modis_lst_export.py. Identical pattern to 18_check_modis_tasks.py.
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
lst_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_lst_v1_")]

print(f"Total LST v1 tasks found: {len(lst_tasks)}")

status_counts = {}
for t in lst_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {status.get('description')} -- {status.get('error_message', 'no message')}")

print("Status breakdown:", status_counts)
print(f"\nCompleted: {status_counts.get('COMPLETED', 0)}")
print(f"Failed: {status_counts.get('FAILED', 0)}")