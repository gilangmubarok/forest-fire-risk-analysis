
import pandas as pd
import joblib

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. Membaca dataset modeling
input_path = "output/modeling_dataset.parquet"
df = pd.read_parquet(input_path)

# 2. Menentukan fitur numerik dan kategorikal
numeric_features = [
    "t2m_c",
    "tp",
    "wind_speed",
    "peat_fraction",
    "wood_fibre_fraction",
    "road_density_km_per_km2",
    "month",
    "year",
    "lat_centre",
    "lon_centre",
    "fire_any_nh",
]

categorical_features = ["province"]

all_features = numeric_features + categorical_features

# 3. Memisahkan data train
train_data = df[df["split"] == "train"]

# 4. Membuat proses scaling dan encoding
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features,
        ),
    ]
)

# 5. Melatih preprocessing hanya menggunakan data train
preprocessor.fit(train_data[all_features])

# 6. Mengubah seluruh fitur
X_processed = preprocessor.transform(df[all_features])

# 7. Mengambil nama fitur hasil transformasi
feature_names = preprocessor.get_feature_names_out()

X_df = pd.DataFrame(
    X_processed,
    columns=feature_names,
    index=df.index
)

# 8. Menyiapkan target dan informasi pembagian data
result = pd.concat(
    [
        df[["cell_id", "time", "target_time", "split"]],
        X_df,
        df[["target_fire_next_month"]].rename(
            columns={"target_fire_next_month": "target"}
        ),
    ],
    axis=1
)

# 9. Menyimpan hasil preprocessing
Path("output").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

result.to_parquet(
    "output/preprocessed_modeling_data.parquet",
    index=False
)

joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

# 10. Menampilkan ringkasan
print("=== PREPROCESSING SELESAI ===")
print("Jumlah baris:", len(result))
print("Jumlah fitur sebelum preprocessing:", len(all_features))
print("Jumlah fitur setelah preprocessing:", len(feature_names))

print("\n=== PEMBAGIAN DATA ===")
print(result["split"].value_counts())

print("\n=== CEK MISSING VALUES ===")
print("Total missing:", result.isnull().sum().sum())

print("\n=== CEK TARGET ===")
print(result["target"].value_counts())

print("\nFile tersimpan:")
print("- output/preprocessed_modeling_data.parquet")
print("- models/preprocessor.joblib")
