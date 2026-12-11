import pandas as pd

file_path = "dataset/panel_eda_enriched_2012_2025.parquet"
df = pd.read_parquet(file_path)

# Mengambil data cell bermasalah
target = df[df["cell_id"] == 5525].copy()

neighbor_cols = [
    col for col in df.columns
    if col.startswith("neighbor_")
]

print("=== NEIGHBOR FEATURE CHECK ===")

for col in neighbor_cols:
    print(
        f"{col}: "
        f"{target[col].notna().sum()} data tersedia "
        f"dari {len(target)}"
    )

print("\n=== CONTOH FITUR NEIGHBOR CELL 5525 ===")
print(
    target[
        ["time"] + neighbor_cols
    ].head(5).to_string(index=False)
)