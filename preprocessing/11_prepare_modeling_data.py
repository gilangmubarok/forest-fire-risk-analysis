
import pandas as pd

# 1. Membaca dataset
df = pd.read_parquet(
    "dataset/panel_eda_enriched_2012_2025.parquet"
)

# 2. Mengurutkan data berdasarkan cell dan waktu
df = df.sort_values(["cell_id", "time"]).copy()

# 3. Membuat target kebakaran bulan berikutnya
df["target_fire_next_month"] = (
    df.groupby("cell_id")["fire_any_nh"].shift(-1)
)

df["target_time"] = (
    df.groupby("cell_id")["time"].shift(-1)
)

# Memastikan target adalah bulan berikutnya
time_diff = (
    df["target_time"].dt.to_period("M")
    - df["time"].dt.to_period("M")
)

print("\n=== PEMERIKSAAN JARAK WAKTU TARGET ===")
print(time_diff.value_counts(dropna=False))

# 4. Memilih fitur untuk modeling
features = [
    "t2m_c",
    "tp",
    "wind_speed",
    "peat_fraction",
    "wood_fibre_fraction",
    "road_density_km_per_km2",
    "month",
    "year",
    "province",
    "lat_centre",
    "lon_centre",
    "fire_any_nh",
]

# Pemeriksaan kualitas fitur modeling
print("\n=== PEMERIKSAAN FITUR MODELING ===")

print("\nMissing values:")
print(df[features].isnull().sum())

print("\nJumlah nilai infinite:")
print(
    df[features]
    .select_dtypes(include="number")
    .isin([float("inf"), float("-inf")])
    .sum()
)

print("\nStatistik fitur numerik:")
print(df[features].describe().round(3).to_string())

# 5. Membuat dataset modeling
model_df = df[
    ["cell_id", "time", "target_time"]
    + features
    + ["target_fire_next_month"]
].copy()

# 6. Menghapus baris yang tidak memiliki target
model_df = model_df.dropna(
    subset=["target_fire_next_month", "target_time"]
)

# 7. Membagi data berdasarkan waktu target
model_df["split"] = "test"

model_df.loc[
    model_df["target_time"].dt.year <= 2022,
    "split"
] = "train"

model_df.loc[
    model_df["target_time"].dt.year == 2023,
    "split"
] = "validation"

# 8. Menyimpan hasil preprocessing
output_path = "output/modeling_dataset.parquet"

model_df.to_parquet(output_path, index=False)

# 9. Menampilkan ringkasan
print("=== MODELING DATASET ===")
print("Jumlah baris:", len(model_df))
print("Jumlah fitur:", len(features))

print("\n=== PEMBAGIAN DATA ===")
print(model_df["split"].value_counts())

print("\n=== DISTRIBUSI TARGET ===")
print(model_df["target_fire_next_month"].value_counts())

print("\nFile tersimpan:", output_path)
