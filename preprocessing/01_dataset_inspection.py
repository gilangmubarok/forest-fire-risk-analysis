
import pandas as pd

# Lokasi dataset
file_path = "dataset/panel_eda_enriched_2012_2025.parquet"

# Membaca dataset
df = pd.read_parquet(file_path)

# Informasi dasar dataset
print("=== DATASET INFORMATION ===")
print("Jumlah baris dan kolom:", df.shape)

print("\n=== DAFTAR KOLOM ===")
print(df.columns.tolist())

print("\n=== TIPE DATA ===")
print(df.dtypes)

print("\n=== 5 DATA PERTAMA ===")
print(df.head())

print("\n=== INFORMASI DATASET ===")
df.info()
