import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

# -----------------------------
# Paths / constants
# -----------------------------
CSV_PATH = "train_u6lujuX_CVtuZ9i (1).csv"
MODEL_PATH = "logistic_regression_model.pkl"
SCALER_PATH = "scaler.pkl"
ENCODERS_PATH = "encoders.pkl"
FEATURES_PATH = "feature_columns.pkl"

TARGET_COL = "Loan_Status"
ID_COL = "Loan_ID"
CAT_COLS = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', TARGET_COL]


# -----------------------------
# Train + Save Artifacts
# -----------------------------
def train_and_save():
    """Train logistic regression and save required artifacts."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at '{CSV_PATH}'")

    df = pd.read_csv(CSV_PATH)
    df = df.dropna()

    # Normalize Dependents column
    df["Dependents"] = df["Dependents"].replace("3+", "3")

    # Encode categorical columns
    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    joblib.dump(encoders, ENCODERS_PATH)

    # Train-Test Split
    X = df.drop(columns=[ID_COL, TARGET_COL])
    y = df[TARGET_COL]

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(X.columns.tolist(), FEATURES_PATH)

    # Logistic Regression Model
    x_train, x_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=200)
    model.fit(x_train, y_train)
    joblib.dump(model, MODEL_PATH)

    print("✅ Model training complete and artifacts saved.")


def ensure_artifacts():
    """Check & create model artifacts if missing."""
    if not all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURES_PATH]):
        print("⚠️ Artifacts missing — training model...")
        train_and_save()
    else:
        print("✅ Artifacts found — skipping training.")


# -----------------------------
# Load Model + Preprocessing
# -----------------------------
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    feature_columns = joblib.load(FEATURES_PATH)

    cat_cols = [col for col in encoders.keys() if col != TARGET_COL]
    cat_maps = {}

    for col in cat_cols:
        le = encoders[col]
        mapping = {cls: idx for idx, cls in enumerate(le.classes_)}
        mapping["_DEFAULT_"] = 0
        cat_maps[col] = mapping

    return model, scaler, encoders, feature_columns, cat_cols, cat_maps


def encode_value(mapping, value):
    if value is None:
        return mapping["_DEFAULT_"]
    value = str(value)
    return mapping.get(value, mapping["_DEFAULT_"])


def preprocess(payload, feature_columns, scaler, cat_cols, cat_maps):
    if "Dependents" in payload and str(payload["Dependents"]) == "3+":
        payload["Dependents"] = "3"

    row = {}
    for col in feature_columns:
        if col in cat_cols:
            row[col] = encode_value(cat_maps[col], payload.get(col))
        else:
            try:
                row[col] = float(payload.get(col, 0))
            except:
                row[col] = 0.0

    X = pd.DataFrame([row], columns=feature_columns)
    return scaler.transform(X)


def predict_from_payload(payload):
    X_scaled = preprocess(payload, FEATURE_COLUMNS, SCALER, CAT_COLS_TR, CAT_MAPS)
    pred = int(MODEL.predict(X_scaled)[0])

    prob = None
    if hasattr(MODEL, "predict_proba"):
        proba = MODEL.predict_proba(X_scaled)[0]
        prob = float(proba[1])

    return {
        "prediction": "Approved" if pred == 1 else "Rejected",
        "probability": prob,
        "model": "LogisticRegression"
    }


# -----------------------------
# Flask App Setup
# -----------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        payload = request.get_json(force=True, silent=True) or {}
        result = predict_from_payload(payload)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400


# -----------------------------
# Run Application
# -----------------------------
if __name__ == "__main__":
    ensure_artifacts()
    MODEL, SCALER, ENCODERS, FEATURE_COLUMNS, CAT_COLS_TR, CAT_MAPS = load_artifacts()
    app.run(debug=True, port=5000)

