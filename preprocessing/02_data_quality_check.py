
import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# 1. Pemeriksaan missing values
print("=== MISSING VALUES ===")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

print(missing)

# 2. Pemeriksaan duplikasi baris
print("\n=== DUPLICATE ROWS ===")
print("Jumlah baris duplikat:", df.duplicated().sum())

# 3. Pemeriksaan duplikasi lokasi dan waktu
print("\n=== DUPLICATE LOCATION-TIME ===")
print(
    "Jumlah duplikasi cell_id dan time:",
    df.duplicated(subset=["cell_id", "time"]).sum()
)

# 4. Distribusi target kebakaran
print("\n=== FIRE TARGET DISTRIBUTION ===")

for column in ["fire_any_nh", "fire_any_lnh"]:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))
    
# 5. Rentang waktu aktual
print("\n=== TIME RANGE ===")
print("Tahun:", df["year"].min(), "-", df["year"].max())
print("Bulan:", df["month"].min(), "-", df["month"].max())

# 6. Jumlah provinsi
print("\n=== PROVINCE ===")
print("Jumlah provinsi:", df["province"].nunique())
print(df["province"].value_counts().head(10))
