
import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Mengambil satu baris per cell_id
cells = (
    df.sort_values("time")
    .drop_duplicates("cell_id")
    .copy()
)

# A. Periksa cell dengan oil_palm_fraction di atas 1
print("=== OIL PALM CELL 1873 ===")

oil_cell = cells[cells["cell_id"] == 1873]

columns = [
    "cell_id",
    "province",
    "lon_centre",
    "lat_centre",
    "cell_area_km2",
    "oil_palm_fraction",
]

print(oil_cell[columns].to_string(index=False))

# B. Periksa 10 cell dengan road density tertinggi
print("\n=== TOP 10 ROAD DENSITY ===")

top_road = cells.nlargest(10, "road_density_km_per_km2")

columns = [
    "cell_id",
    "province",
    "lon_centre",
    "lat_centre",
    "cell_area_km2",
    "road_length_km",
    "road_density_km_per_km2",
]

print(top_road[columns].to_string(index=False))

# C. Bandingkan road density dengan hasil perhitungan
print("\n=== ROAD DENSITY FORMULA CHECK ===")

cells["calculated_density"] = (
    cells["road_length_km"] / cells["cell_area_km2"]
)

cells["density_difference"] = (
    cells["road_density_km_per_km2"] - cells["calculated_density"]
)

print("Rata-rata selisih:", cells["density_difference"].abs().mean())
print("Selisih maksimum :", cells["density_difference"].abs().max())

print("\nContoh 10 sel dengan selisih terbesar:")

print(
    cells.nlargest(10, "density_difference", keep="all")[
        [
            "cell_id",
            "province",
            "road_length_km",
            "cell_area_km2",
            "road_density_km_per_km2",
            "calculated_density",
            "density_difference",
        ]
    ].to_string(index=False)
)

# D. Periksa apakah fitur geografis berubah sepanjang waktu
print("\n=== CONSISTENCY PER CELL ===")

geographic_columns = [
    "oil_palm_fraction",
    "road_length_km",
    "road_density_km_per_km2",
    "cell_area_km2",
]

for col in geographic_columns:
    variation = df.groupby("cell_id")[col].nunique()
    print(f"{col}: {int((variation > 1).sum())} cell berubah nilainya")
