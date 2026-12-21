"""
PROJECT KAIROS - Check status of Sentinel-1 SAR export tasks
Script: 23_check_sar_tasks.py
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
sar_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_s1sar_")]

print(f"Total Sentinel-1 SAR tasks found: {len(sar_tasks)}")

status_counts = {}
for t in sar_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {status.get('description')} -- {status.get('error_message', 'no message')}")

print("Status breakdown:", status_counts)
print(f"\nCompleted: {status_counts.get('COMPLETED', 0)}")
print(f"Failed: {status_counts.get('FAILED', 0)}")