import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

# Post-imputation MinMaxScaler bounds reconstructed from the notebook's
# descriptive statistics and saved transformed rows, in model feature order.
FEATURES = {
    "Pregnancies": (0, 17),
    "Glucose": (44, 199),
    "BloodPressure": (24, 122),
    "SkinThickness": (7, 99),
    "Insulin": (14, 846),
    "BMI": (18.2, 67.1),
    "DiabetesPedigreeFunction": (0.078, 2.420),
    "Age": (21, 81),
}
INTEGER_FIELDS = {"Pregnancies", "Age"}

with (ROOT / "Diabetes Prediction.pkl").open("rb") as model_file:
    model = pickle.load(model_file)
if list(model.feature_names_in_) != list(FEATURES) or list(model.classes_) != [0, 1]:
    raise RuntimeError("The installed model does not match the notebook schema.")


def scale(values):
    return pd.DataFrame([{
        field: (values[field] - low) / (high - low)
        for field, (low, high) in FEATURES.items()
    }])


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/hospital.webp")
def artwork():
    return send_from_directory(ROOT, "hospital.webp", mimetype="image/webp")


@app.post("/predict")
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send the eight intake measurements as JSON."), 400

    values = {}
    errors = {}
    for field, (low, high) in FEATURES.items():
        raw = body.get(field)
        try:
            if type(raw) not in (int, float):
                raise ValueError
            value = float(raw)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError
            if field in INTEGER_FIELDS and not value.is_integer():
                raise ValueError
            values[field] = value
        except (ValueError, OverflowError):
            kind = "a whole number" if field in INTEGER_FIELDS else "a number"
            errors[field] = f"Enter {kind} between {low:g} and {high:g}."

    if errors:
        return jsonify(error="Check the highlighted measurements.", fields=errors), 400

    scaled = scale(values)
    response = jsonify(
        prediction=int(model.predict(scaled)[0]),
        positive_score=float(model.predict_proba(scaled)[0, 1]),
    )
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
