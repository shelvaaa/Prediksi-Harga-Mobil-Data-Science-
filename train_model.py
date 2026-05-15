"""
train_model.py
Training model prediksi harga mobil
menggunakan dataset nyata.
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =====================================================
# LOAD DATASET
# =====================================================

BASE_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(BASE_DIR, "Car_sales.xls")

# File sebenarnya format CSV
df = pd.read_csv(DATASET_PATH)

print("=" * 60)
print("DATASET AWAL")
print("=" * 60)

print(df.head())
print(df.info())

# =====================================================
# RENAME KOLOM
# Agar sinkron dengan interface Flask
# =====================================================

df = df.rename(columns={
    "Power_perf_factor": "power_perf_factor",
    "__year_resale_value": "year_resale_value",
    "Engine_size": "engine_size",
    "Curb_weight": "curb_weight",
    "Fuel_capacity": "fuel_capacity",
    "Price_in_thousands": "price"
})

# =====================================================
# FITUR HASIL ANALISIS
# =====================================================

selected_features = [
    "power_perf_factor",
    "year_resale_value",
    "engine_size",
    "curb_weight",
    "fuel_capacity"
]

target = "price"

# =====================================================
# AMBIL DATA YANG DIGUNAKAN
# =====================================================

model_df = df[selected_features + [target]].copy()

# =====================================================
# PREPROCESSING
# =====================================================

print("\nMissing value sebelum preprocessing:")
print(model_df.isnull().sum())

# Pastikan semua numerik
for col in model_df.columns:
    model_df[col] = pd.to_numeric(
        model_df[col],
        errors="coerce"
    )

# Isi missing value dengan median
for col in model_df.columns:
    median_value = model_df[col].median()
    model_df[col] = model_df[col].fillna(median_value)

# Hapus duplikat
model_df = model_df.drop_duplicates()

# Hapus data tidak valid
model_df = model_df[
    (model_df["power_perf_factor"] > 0) &
    (model_df["year_resale_value"] > 0) &
    (model_df["engine_size"] > 0) &
    (model_df["curb_weight"] > 0) &
    (model_df["fuel_capacity"] > 0) &
    (model_df["price"] > 0)
]

print("\nMissing value setelah preprocessing:")
print(model_df.isnull().sum())

print("\nUkuran dataset:")
print(model_df.shape)

# =====================================================
# SPLIT DATA
# =====================================================

X = model_df[selected_features]
y = model_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# TRAIN MODEL
# =====================================================

model = LinearRegression()

model.fit(X_train_scaled, y_train)

# =====================================================
# EVALUASI
# =====================================================

y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("HASIL EVALUASI")
print("=" * 60)

print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

# =====================================================
# KOEFISIEN MODEL
# =====================================================

print("\nKoefisien:")

for feature, coef in zip(selected_features, model.coef_):
    print(f"{feature:<25}: {coef:.4f}")

# =====================================================
# SAVE MODEL
# =====================================================

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

print("\nModel berhasil disimpan!")
print("model.pkl")
print("scaler.pkl")