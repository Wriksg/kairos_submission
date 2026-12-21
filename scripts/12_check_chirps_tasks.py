"""
PROJECT KAIROS - Check status of CHIRPS export tasks
Script: 12_check_chirps_tasks.py
"""

import ee
ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
chirps_tasks = [t for t in tasks if t.config.get("description", "").startswith("kairos_chirps_")]

print(f"Found {len(chirps_tasks)} CHIRPS-related tasks.\n")

status_counts = {}
for t in chirps_tasks:
    status = t.status()
    state = status.get("state")
    status_counts[state] = status_counts.get(state, 0) + 1
    desc = status.get("description")
    if state in ("FAILED", "CANCELLED"):
        print(f"  [{state}] {desc} -- {status.get('error_message', 'no message')}")

print("\nSummary:")
for state, count in status_counts.items():
    print(f"  {state}: {count}")