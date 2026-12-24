import json

with open('data/processed/geo_omega/dem_basin_flow_weights_76.json') as f:
    data = json.load(f)

print(type(data))

if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))
    for k, v in data.items():
        type_str = str(type(v))
        has_len = hasattr(v, '__len__')
        len_str = f"(len={len(v)})" if has_len else ""
        print(f"  {k}: {type_str} {len_str}")
        if isinstance(v, list) and len(v) > 0:
            print(f"    sample[0]: {v[0]}")
        if isinstance(v, dict) and len(v) > 0:
            first_key = list(v.keys())[0]
            print(f"    sample key: {first_key} -> {v[first_key]}")
elif isinstance(data, list):
    print(f"Top-level list, len={len(data)}")
    if len(data) > 0:
        print(f"sample[0]: {data[0]}")