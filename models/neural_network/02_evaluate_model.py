
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# 1. Memuat dataset hasil preprocessing
df = pd.read_parquet("output/preprocessed_modeling_data.parquet")

# 2. Memisahkan data test
test_df = df[df["split"] == "test"].copy()

# 3. Menentukan kolom fitur
metadata_columns = ["cell_id", "time", "target_time", "split", "target"]
feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X_test = test_df[feature_columns].to_numpy(dtype="float32")
y_test = test_df["target"].to_numpy(dtype="int32")

# 4. Memuat model Neural Network
model = tf.keras.models.load_model("models/neural_network.keras")

# 5. Melakukan prediksi
y_probability = model.predict(X_test, verbose=0).ravel()
y_pred = (y_probability >= 0.3).astype("int32")

# 6. Menghitung metrik evaluasi
print("\n=== HASIL EVALUASI MODEL ===")
print(f"Jumlah data test : {len(y_test)}")
print(f"Jumlah fitur     : {len(feature_columns)}")

print(f"\nAccuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
print(f"F1-Score  : {f1_score(y_test, y_pred, zero_division=0):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_probability):.4f}")

# 7. Confusion matrix
print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

# 8. Classification report
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Tidak Terjadi Kebakaran", "Terjadi Kebakaran"],
    zero_division=0
))
