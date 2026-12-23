"""
KAIROS-GEO-Omega — Pillar 1 (Inversion input monitoring)
Script: 34_check_wcm_tasks.py

Checks status of the kairos_s1wcm_* export tasks dispatched by
33_sentinel1_wcm_export.py.
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
wcm_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_s1wcm_")]

print(f"Total S1 WCM tasks found: {len(wcm_tasks)}")

status_counts = {}
for t in wcm_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {status.get('description')} -- {status.get('error_message', 'no message')}")

print("Status breakdown:", status_counts)
print(f"\nCompleted: {status_counts.get('COMPLETED', 0)}")
print(f"Failed: {status_counts.get('FAILED', 0)}")