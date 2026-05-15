from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os

app = Flask(__name__)

# =====================================================
# LOAD MODEL
# =====================================================

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, "model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# =====================================================
# HOME
# =====================================================

@app.route("/")
def home():
    return render_template("index.html")

# =====================================================
# PREDICT
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        required_fields = [
            "power_perf_factor",
            "year_resale_value",
            "engine_size",
            "curb_weight",
            "fuel_capacity",
        ]

        # Validasi field
        for field in required_fields:
            if field not in data:
                return jsonify({
                    "error": f"Field {field} tidak ditemukan"
                }), 400

        # Ambil data
        features = np.array([[
            float(data["power_perf_factor"]),
            float(data["year_resale_value"]),
            float(data["engine_size"]),
            float(data["curb_weight"]),
            float(data["fuel_capacity"]),
        ]])

        # Scaling
        scaled_features = scaler.transform(features)

        # Prediksi
        prediction = model.predict(scaled_features)[0]

        return jsonify({
            "prediction": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":
    app.run(debug=True)