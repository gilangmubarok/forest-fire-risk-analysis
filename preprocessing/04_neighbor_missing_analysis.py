import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

col = "neighbor_fire_any_nh_mean"

# Mengambil baris yang memiliki missing value
missing = df[df[col].isna()].copy()

print("=== NEIGHBOR MISSING ANALYSIS ===")
print("Total missing:", len(missing))
print("Jumlah cell terdampak:", missing["cell_id"].nunique())
print("Jumlah periode terdampak:", missing["time"].nunique())

print("\n=== MISSING PER BULAN ===")
print(
    missing.groupby("month").size().to_string()
)

print("\n=== MISSING PER PROVINSI ===")
print(
    missing.groupby("province").size().to_string()
)

print("\n=== DETAIL DATA MISSING ===")
print(
    missing[
        ["cell_id", "time", "province", "lon_centre", "lat_centre"]
    ].to_string(index=False)
)
