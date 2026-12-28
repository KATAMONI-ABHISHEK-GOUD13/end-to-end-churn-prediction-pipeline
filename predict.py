"""Predict customer churn from the command line.

Modes
-----
# Interactive: prompts for each field (Enter accepts the shown default)
python predict.py

# One-shot from a JSON file of feature -> value
python predict.py --input customer.json

# Run a built-in example
python predict.py --example
"""

from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.joblib"
SCHEMA_PATH = "models/schema.json"


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(SCHEMA_PATH) as f:
        schema = json.load(f)
    return model, schema


def defaults_record(schema: dict) -> dict:
    rec = {c: m["default"] for c, m in schema["numeric"].items()}
    rec.update({c: m["default"] for c, m in schema["categorical"].items()})
    return rec


def prompt_record(schema: dict) -> dict:
    rec = defaults_record(schema)
    print("\nEnter customer details (press Enter to keep the [default]):\n")
    for col in schema["order"]:
        if col in schema["numeric"]:
            d = schema["numeric"][col]["default"]
            raw = input(f"  {col} [{d}]: ").strip()
            if raw:
                rec[col] = float(raw)
        elif col in schema["categorical"]:
            meta = schema["categorical"][col]
            choices = "/".join(meta["choices"])
            raw = input(f"  {col} ({choices}) [{meta['default']}]: ").strip()
            if raw:
                rec[col] = raw
    return rec


def predict(model, schema, record: dict):
    full = defaults_record(schema)
    full.update(record)  # user values override defaults
    row = pd.DataFrame([full])[schema["order"]]
    prob = float(model.predict_proba(row)[:, 1][0])
    label = "WILL CHURN" if prob >= 0.5 else "will stay"
    band = "HIGH" if prob >= 0.66 else "MEDIUM" if prob >= 0.33 else "LOW"
    return prob, label, band


EXAMPLE = {
    "gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "InternetService": "Fiber optic",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0,
}


def main():
    ap = argparse.ArgumentParser(description="Predict customer churn.")
    ap.add_argument("--input", help="Path to a JSON file of feature -> value.")
    ap.add_argument("--example", action="store_true", help="Score a built-in example.")
    args = ap.parse_args()

    model, schema = load_artifacts()

    if args.example:
        record = EXAMPLE
    elif args.input:
        with open(args.input) as f:
            record = json.load(f)
    else:
        record = prompt_record(schema)

    prob, label, band = predict(model, schema, record)
    print("\n" + "=" * 44)
    print(f"  Churn probability : {prob:.1%}")
    print(f"  Prediction        : {label}")
    print(f"  Risk band         : {band}")
    print("=" * 44 + "\n")


if __name__ == "__main__":
    main()
