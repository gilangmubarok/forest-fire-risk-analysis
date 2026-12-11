
import pandas as pd

# Membaca dataset
file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Kolom numerik yang akan diperiksa
features = [
    "t2m",
    "t2m_c",
    "tp",
    "wind_speed",
    "u10",
    "v10",
    "peat_fraction",
    "oil_palm_fraction",
    "wood_fibre_fraction",
    "road_density_km_per_km2",
    "road_length_km",
    "cell_area_km2",
]

# Menghitung statistik setiap fitur
print("=== FEATURE DISTRIBUTION CHECK ===")

for col in features:
    print(f"\n--- {col} ---")

    print("Jumlah data kosong :", df[col].isna().sum())
    print("Minimum            :", df[col].min())
    print("Persentil 1%       :", df[col].quantile(0.01))
    print("Q1 (25%)           :", df[col].quantile(0.25))
    print("Median (50%)       :", df[col].median())
    print("Q3 (75%)           :", df[col].quantile(0.75))
    print("Persentil 99%      :", df[col].quantile(0.99))
    print("Maksimum           :", df[col].max())
    print("Rata-rata          :", df[col].mean())
    print("Standar deviasi    :", df[col].std())
