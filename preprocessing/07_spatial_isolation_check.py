import pandas as pd
import numpy as np

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Mengambil satu baris untuk setiap cell
cells = df.groupby("cell_id").first().reset_index()

# Menghitung jarak antarlokasi
def calculate_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 6371 * 2 * np.arcsin(np.sqrt(a))


target = cells[cells["cell_id"] == 5525].iloc[0]

cells["distance_km"] = calculate_distance(
    target["lat_centre"],
    target["lon_centre"],
    cells["lat_centre"],
    cells["lon_centre"]
)

cells = cells[cells["cell_id"] != 5525]

print("=== SPATIAL ISOLATION CHECK ===")

for radius in [30, 50, 60, 100, 150, 200]:
    count = (cells["distance_km"] <= radius).sum()
    print(f"Cell dalam radius {radius} km: {count}")

print("\n=== 10 CELL TERDEKAT ===")

print(
    cells.nsmallest(10, "distance_km")[
        ["cell_id", "province", "distance_km"]
    ].to_string(index=False)
)

print("\n=== PERBANDINGAN FITUR NEIGHBOR ===")

neighbor_col = "neighbor_fire_any_nh_mean"

nearest_ids = cells.nsmallest(5, "distance_km")["cell_id"]

comparison = df[
    df["cell_id"].isin(nearest_ids)
].groupby("cell_id")[neighbor_col].agg(
    available="count",
    missing=lambda x: x.isna().sum()
)

print(comparison.to_string())