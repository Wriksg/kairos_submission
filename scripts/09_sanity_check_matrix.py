import pandas as pd

df = pd.read_csv("data/processed/reservoir_road_matrix.csv")

print("First 10 rows:")
print(df.head(10))

print("\nDistance stats per reservoir:")
print(df.groupby("reservoir_id")["distance_km"].agg(["min", "max", "mean", "count"]))

print("\nTop 5 longest routes:")
print(df.sort_values("distance_km", ascending=False).head(5))

print("\nTop 5 shortest routes:")
print(df.sort_values("distance_km", ascending=True).head(5))