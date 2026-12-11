import pandas as pd
import numpy as np

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Mengambil satu baris untuk setiap cell
cells = df.groupby("cell_id").first().reset_index()

# Lokasi yang bermasalah
target = cells[cells["cell_id"] == 5525].iloc[0]

# Menghitung jarak lokasi lain dari cell 5525
lat1 = np.radians(target["lat_centre"])
lon1 = np.radians(target["lon_centre"])

lat2 = np.radians(cells["lat_centre"])
lon2 = np.radians(cells["lon_centre"])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1) * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

cells["distance_km"] = (
    6371 * 2 * np.arcsin(np.sqrt(a))
)

# Menampilkan 10 lokasi terdekat
nearest = cells[
    cells["cell_id"] != 5525
].nsmallest(10, "distance_km")

print("=== TARGET LOCATION ===")
print(target[[
    "cell_id", "province", "lon_centre", "lat_centre"
]])

print("\n=== 10 NEAREST CELLS ===")
print(nearest[[
    "cell_id",
    "province",
    "lon_centre",
    "lat_centre",
    "distance_km",
    "neighbor_fire_any_nh_mean"
]].to_string(index=False))

# Memeriksa kondisi data cell 5525
target_data = df[df["cell_id"] == 5525]

print("\n=== TARGET CELL DATA QUALITY ===")
print("Jumlah baris:", len(target_data))
print(
    "Missing values per kolom:"
)
print(
    target_data.isna().sum()[
        target_data.isna().sum() > 0
    ].to_string()
)