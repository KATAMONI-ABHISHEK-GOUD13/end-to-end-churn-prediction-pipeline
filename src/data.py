"""Load and clean the Telco Customer Churn dataset.

The raw file has two real-world quirks this module fixes:

1. ``TotalCharges`` is stored as text and contains 11 blank strings. These rows
   are all brand-new customers (``tenure == 0``) who have not been billed yet, so
   the correct value is 0 rather than a dropped row or a median guess.
2. ``SeniorCitizen`` is encoded 0/1 but is really categorical, so we cast it to
   string to keep it out of the scaled numeric block.
"""

from __future__ import annotations

import pandas as pd

TARGET = "Churn"
DROP_COLS = ["customerID"]


def load_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` where ``y`` is 1 for churn, 0 otherwise."""
    df = pd.read_csv(path)

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # TotalCharges: text -> numeric; blanks (new customers) -> 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna(), "TotalCharges"] = 0.0

    # SeniorCitizen is a flag, not a magnitude.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).astype("object")

    y = (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=[TARGET])
    return X, y


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into (numeric, categorical), robust to pandas 3.0 'str'."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical
