import ee

ee.Initialize(project='arnab1-515615')

tasks = ee.batch.Task.list()
era5_tasks = [t for t in tasks if "era5_dekadal_" in t.config.get("description", "")]

status_counts = {}
for t in era5_tasks:
    status = t.state
    status_counts[status] = status_counts.get(status, 0) + 1

print("Total ERA5 tasks found:", len(era5_tasks))
print("Status breakdown:", status_counts)

completed = [t for t in era5_tasks if t.state == "COMPLETED"]
failed = [t for t in era5_tasks if t.state == "FAILED"]

print(f"\nCompleted: {len(completed)}")
print(f"Failed: {len(failed)}")

if failed:
    print("\nFailed task descriptions:")
    for t in failed:
        print(" -", t.config.get("description"), "| error:", t.status().get("error_message"))