"""Feature engineering + preprocessing.

``FeatureEngineer`` is a stateless sklearn transformer so the engineered columns
are computed *inside* the saved pipeline. That guarantees the CLI applies the
exact same transformations at inference time as during training, with no risk of
train/serve skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Service add-ons used to derive how "bundled in" a customer is.
_SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

# Columns added by FeatureEngineer (so the preprocessor knows about them).
ENGINEERED_NUMERIC = ["num_services", "charges_per_tenure"]
ENGINEERED_CATEGORICAL = ["tenure_group", "is_new_customer"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain features. No fitting required."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # How many add-on services the customer actually uses.
        counts = np.zeros(len(X), dtype=int)
        for col in _SERVICE_COLS:
            if col in X.columns:
                counts += (X[col].astype(str) == "Yes").to_numpy().astype(int)
        if "InternetService" in X.columns:
            counts += (X["InternetService"].astype(str) != "No").to_numpy().astype(int)
        X["num_services"] = counts

        # Spend per month of tenure (guards against divide-by-zero).
        X["charges_per_tenure"] = X["TotalCharges"] / (X["tenure"].clip(lower=0) + 1)

        # Tenure life-stage buckets (churn is heavily front-loaded).
        X["tenure_group"] = pd.cut(
            X["tenure"], bins=[-1, 12, 24, 48, 60, 1e9],
            labels=["0-12", "12-24", "24-48", "48-60", "60+"],
        ).astype(str)

        X["is_new_customer"] = np.where(X["tenure"] <= 3, "Yes", "No")
        return X


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])
