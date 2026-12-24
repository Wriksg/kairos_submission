"""
Cancel pending Part 8 overlay tasks so they can be redispatched with the
corrected region (actual taluka geometries instead of bounding box).
"""

import ee

ee.Initialize(project='arnab1-515615')

tasks = ee.data.getTaskList()
cancelled = 0
for t in tasks:
    if t.get('description', '').startswith('part8_overlay_') and t.get('state') in ('READY', 'RUNNING'):
        ee.data.cancelTask(t['id'])
        print(f"Cancelled {t['description']} (was {t.get('state')})")
        cancelled += 1

print(f"\n{cancelled} task(s) cancelled.")
print("Note: part8_overlay_2017_08_dekad1_cloudblind already COMPLETED — left as-is "
      "(will be redispatched too, to keep all 4 consistently sized)")