
import pandas as pd
import tensorflow as tf

from pathlib import Path
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Membaca data hasil preprocessing
df = pd.read_parquet(
    "output/preprocessed_modeling_data.parquet"
)

# 2. Menentukan kolom fitur
metadata_columns = [
    "cell_id",
    "time",
    "target_time",
    "split",
    "target",
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

# 3. Memisahkan data train dan validation
train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

X_train = train_df[feature_columns].to_numpy(dtype="float32")
y_train = train_df["target"].to_numpy(dtype="float32")

X_val = val_df[feature_columns].to_numpy(dtype="float32")
y_val = val_df["target"].to_numpy(dtype="float32")

# 4. Membuat arsitektur Neural Network
model = Sequential([
    Input(shape=(len(feature_columns),)),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid"),
])

# 5. Mengatur proses pelatihan
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ],
)

# 6. Menghentikan training jika performa validation tidak membaik
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
    ),
]

# 7. Melatih model
print("=== NEURAL NETWORK TRAINING ===")
print("Jumlah fitur:", len(feature_columns))
print("Data train:", len(X_train))
print("Data validation:", len(X_val))

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=256,
    callbacks=callbacks,
    verbose=1,
)

# 8. Menampilkan evaluasi validation
print("\n=== VALIDATION RESULT ===")
results = model.evaluate(X_val, y_val, verbose=0)

for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")

# 9. Menyimpan model dan riwayat training
Path("models").mkdir(exist_ok=True)
Path("output").mkdir(exist_ok=True)

model.save("models/neural_network.keras")

pd.DataFrame(history.history).to_csv(
    "output/training_history.csv",
    index=False,
)

print("\nModel tersimpan: models/neural_network.keras")
print("Riwayat training: output/training_history.csv")
