
import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Memeriksa jumlah lokasi dan periode
print("=== PANEL DATA ===")
print("Jumlah cell_id:", df["cell_id"].nunique())
print("Jumlah periode:", df["time"].nunique())
print("Jumlah baris:", len(df))

# Memeriksa pola missing values berdasarkan tahun
columns = [
    "fire_any_nh_lag1",
    "fire_any_nh_lag2",
    "fire_any_nh_lag3",
    "fire_any_nh_lag12",
    "neighbor_fire_any_nh_mean",
]

print("\n=== MISSING VALUES PER TAHUN ===")
for col in columns:
    print(f"\nKolom: {col}")
    result = df.groupby("year")[col].apply(
        lambda x: x.isna().sum()
    )
    print(result.to_string())

# Memeriksa missing values pada periode awal
print("\n=== DATA BULAN AWAL ===")
sample = df.sort_values(["cell_id", "time"])

print(
    sample[
        ["cell_id", "time"] + columns
    ].groupby("cell_id").head(2).head(20).to_string(index=False)
)