from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)  # allows Node.js to talk to this server

# ── Load saved model, scaler, features ───────────────────
model    = joblib.load("model.pkl")
scaler   = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")
print("✅ Model loaded and ready!")

# ── Prediction route ──────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        # 1. Get data sent from Node.js
        data = request.get_json()
        print("📥 Received data:", data)

        # 2. Build a dataframe from the input
        input_df = pd.DataFrame([{
            "Pregnancies":              data["pregnancies"],
            "Glucose":                  data["glucose"],
            "BloodPressure":            data["bloodPressure"],
            "SkinThickness":            data["skinThickness"],
            "Insulin":                  data["insulin"],
            "BMI":                      data["bmi"],
            "DiabetesPedigreeFunction": data["dpf"],
            "Age":                      data["age"],

            # Engineered features — same logic as train.py
            "BMI_Category":  0 if data["bmi"] < 18.5 else
                             1 if data["bmi"] < 25    else
                             2 if data["bmi"] < 30    else 3,

            "Glucose_Level": 0 if data["glucose"] < 100 else
                             1 if data["glucose"] < 125 else 2,

            "Age_Group":     0 if data["age"] < 30 else
                             1 if data["age"] < 45 else
                             2 if data["age"] < 60 else 3
        }])

        # 3. Scale it the same way as training
        scaled = scaler.transform(input_df)

        # 4. Predict
        prediction  = model.predict(scaled)[0]         # 0 or 1
        probability = model.predict_proba(scaled)[0][1] # 0.0 to 1.0

        # 5. Decide risk level
        if probability > 0.6:
            risk = "High"
        elif probability > 0.4:
            risk = "Medium"
        else:
            risk = "Low"

        # 6. Send result back to Node.js
        return jsonify({
            "prediction":  int(prediction),
            "probability": round(float(probability) * 100, 2),
            "risk":        risk
        })

    except Exception as e:
        print("❌ Error:", str(e))
        return jsonify({"error": str(e)}), 400


# ── Health check route ────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Flask is running ✅"})


# ── Start server ──────────────────────────────────────────
if __name__ == "__main__":
    app.run(port=5001, debug=True)