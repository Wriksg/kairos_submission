"""
Script 41: Check Sub-Taluka Geostats export task status (Pillar 4)
Polls GEE for the completion status of tasks dispatched by
scripts/40_subtaluka_geostats_export.py.
"""

import ee
import time

ee.Initialize(project='arnab1-515615')

TASK_PREFIX = 'kairos_subtaluka_geostats_'


def get_relevant_tasks():
    """Return all GEE tasks whose description matches our geostats export prefix."""
    all_tasks = ee.data.getTaskList()
    return [t for t in all_tasks if t.get('description', '').startswith(TASK_PREFIX)]


def summarize(tasks):
    status_counts = {}
    for t in tasks:
        state = t.get('state', 'UNKNOWN')
        status_counts[state] = status_counts.get(state, 0) + 1
    return status_counts


def print_task_table(tasks):
    print(f"\n{'Description':<35} {'State':<12} {'Started':<12}")
    print('-' * 61)
    for t in sorted(tasks, key=lambda x: x.get('description', '')):
        desc = t.get('description', 'unknown')
        state = t.get('state', 'UNKNOWN')
        start_time = t.get('start_timestamp_ms')
        start_str = time.strftime('%Y-%m-%d', time.localtime(start_time / 1000)) if start_time else '—'
        print(f"{desc:<35} {state:<12} {start_str:<12}")


def main():
    tasks = get_relevant_tasks()

    if not tasks:
        print(f"No tasks found with prefix '{TASK_PREFIX}'. "
              f"Did you run scripts/40_subtaluka_geostats_export.py first?")
        return

    print_task_table(tasks)
    counts = summarize(tasks)
    print(f"\nStatus summary: {counts}")

    total = len(tasks)
    completed = counts.get('COMPLETED', 0)
    failed = counts.get('FAILED', 0)
    running = counts.get('RUNNING', 0)
    ready = counts.get('READY', 0)

    print(f"\n{completed}/{total} completed, {failed} failed, "
          f"{running} running, {ready} queued/ready")

    if failed > 0:
        print("\n⚠️  Failed tasks:")
        for t in tasks:
            if t.get('state') == 'FAILED':
                print(f"  - {t.get('description')}: "
                      f"{t.get('error_message', 'no error message available')}")

    if completed == total:
        print("\n✅ All Sub-Taluka Geostats export tasks completed successfully.")
        print("Next: inspect the 2023 CSV, verify columns/bounds, then dispatch 2002-2024.")
    else:
        print(f"\n⏳ {total - completed} task(s) still pending/running. "
              f"Re-run this script to check again, or wait and poll.")


if __name__ == '__main__':
    main()