from pathlib import Path

from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

app = Flask(__name__)

artifacts_dir = Path(__file__).resolve().parent.parent / "artifacts"
model = keras.models.load_model(artifacts_dir / "model.keras")
preprocess = joblib.load(artifacts_dir / "preprocess.joblib")
meta = joblib.load(artifacts_dir / "meta.joblib")

USE_LOG = meta.get("use_log_target", True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    user_input = {
        "miles_driven": float(request.form.get("miles_driven")),
        "engine_liters": float(request.form.get("engine_liters")),
        "Seats": int(request.form.get("Seats")),
        "manufacture": int(request.form.get("manufacture")),
        "fuel_type": request.form.get("fuel_type"),
        "transmission": request.form.get("transmission"),
        "ownership": request.form.get("ownership"),
        "car_name": request.form.get("car_name", "").strip()
    }

    # Build dataframe
    X = pd.DataFrame([user_input])

    # ✅ Ensure columns match training exactly
    if hasattr(preprocess, "feature_names_in_"):
        expected_cols = list(preprocess.feature_names_in_)
    else:
        expected_cols = meta["feature_columns"]

    for col in expected_cols:
        if col not in X.columns:
            X[col] = 0
    X = X[expected_cols]

    # Preprocess + predict
    Xp = preprocess.transform(X)
    pred = float(model.predict(Xp, verbose=0)[0][0])
    price = np.expm1(pred) if USE_LOG else pred

    # ✅ Clamp negative prices
    price = max(0.0, float(price))

    # Ranges (if present)
    intervals = meta.get("intervals", None)
    if intervals:
        interval_80 = intervals["80"]
        interval_90 = intervals["90"]

        low_80  = max(0.0, price + interval_80[0])
        high_80 = max(0.0, price + interval_80[1])
        low_90  = max(0.0, price + interval_90[0])
        high_90 = max(0.0, price + interval_90[1])
    else:
        # fallback: no ranges saved
        low_80 = high_80 = low_90 = high_90 = None

    # Friendly label
    year = request.form["manufacture"]
    car_label = f"{year} {user_input['car_name']}".strip() if user_input["car_name"] else f"{year} vehicle"

    return render_template(
        "result.html",
        car_label=car_label,
        price=round(price, 2),
        low_80=None if low_80 is None else round(low_80, 2),
        high_80=None if high_80 is None else round(high_80, 2),
        low_90=None if low_90 is None else round(low_90, 2),
        high_90=None if high_90 is None else round(high_90, 2),
    )

if __name__ == "__main__":
    app.run(debug=True)
