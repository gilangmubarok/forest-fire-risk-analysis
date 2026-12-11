
import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# 1. Periksa nilai oil_palm_fraction
print("=== OIL PALM FRACTION ===")

oil_palm_invalid = df[df["oil_palm_fraction"] > 1]

print("Jumlah nilai di atas 1:", len(oil_palm_invalid))
print(
    oil_palm_invalid[
        ["cell_id", "province", "year", "month", "oil_palm_fraction"]
    ].head(15).to_string(index=False)
)

# 2. Periksa nilai ekstrem road density
print("\n=== TOP 10 ROAD DENSITY ===")

road_density_top = (
    df.sort_values("road_density_km_per_km2", ascending=False)
    .drop_duplicates("cell_id")
    .head(10)
)

print(
    road_density_top[
        ["cell_id", "province", "road_density_km_per_km2"]
    ].to_string(index=False)
)

# 3. Periksa nilai ekstrem road length
print("\n=== TOP 10 ROAD LENGTH ===")

road_length_top = (
    df.sort_values("road_length_km", ascending=False)
    .drop_duplicates("cell_id")
    .head(10)
)

print(
    road_length_top[
        ["cell_id", "province", "road_length_km"]
    ].to_string(index=False)
)

# 4. Periksa apakah nilai fraksi lainnya melebihi 1
print("\n=== FRACTION CHECK ===")

fraction_columns = [
    "peat_fraction",
    "oil_palm_fraction",
    "wood_fibre_fraction",
]

for col in fraction_columns:
    print(f"\n{col}")
    print("Nilai di bawah 0:", (df[col] < 0).sum())
    print("Nilai di atas 1:", (df[col] > 1).sum())
