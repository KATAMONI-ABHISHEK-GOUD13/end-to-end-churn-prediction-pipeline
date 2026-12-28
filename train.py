"""End-to-end training pipeline for Telco customer churn.

Steps: load & clean -> EDA -> train/test split -> compare 3 models with
stratified cross-validation -> hyperparameter-tune the best -> evaluate on the
held-out test set -> save the final pipeline + an input schema for the CLI.

    python train.py --data data/telco_churn.csv
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

from src.data import column_types, load_data
from src.eda import run_eda
from src.evaluate import evaluate
from src.models import get_models, make_pipeline

warnings.filterwarnings("ignore")
REPORTS, MODELS = "reports", "models"
SEED = 42


def cv_compare(models, numeric, categorical, X_train, y_train, cv):
    """Cross-validate every candidate; return a results dict."""
    scoring = ["roc_auc", "f1", "accuracy"]
    rows = {}
    for name, (estimator, _) in models.items():
        pipe = make_pipeline(estimator, numeric, categorical)
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        rows[name] = {
            "roc_auc": (scores["test_roc_auc"].mean(), scores["test_roc_auc"].std()),
            "f1": (scores["test_f1"].mean(), scores["test_f1"].std()),
            "accuracy": (scores["test_accuracy"].mean(), scores["test_accuracy"].std()),
        }
        print(f"  {name:24s} ROC-AUC={rows[name]['roc_auc'][0]:.4f}"
              f" (+/-{rows[name]['roc_auc'][1]:.4f})  F1={rows[name]['f1'][0]:.4f}")
    return rows


def plot_cv(rows: dict, path: str):
    names = list(rows.keys())
    auc = [rows[n]["roc_auc"][0] for n in names]
    err = [rows[n]["roc_auc"][1] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, auc, yerr=err, capsize=5, color="#4C72B0")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0.5, 0.9); ax.set_ylabel("CV ROC-AUC (mean +/- std)")
    ax.set_title("Cross-validated model comparison")
    plt.xticks(rotation=15)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def build_schema(X: pd.DataFrame, numeric, categorical) -> dict:
    """Per-column metadata so the CLI can prompt and fill sensible defaults."""
    schema = {"numeric": {}, "categorical": {}, "order": list(X.columns)}
    for c in numeric:
        schema["numeric"][c] = {"default": float(round(X[c].median(), 2))}
    for c in categorical:
        vc = X[c].astype(str).value_counts()
        schema["categorical"][c] = {
            "choices": vc.index.tolist(),
            "default": vc.index[0],
        }
    return schema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telco_churn.csv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    os.makedirs(REPORTS, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)

    print("Loading & cleaning data ...")
    X, y = load_data(args.data)
    numeric, categorical = column_types(X)
    # Include engineered columns so the preprocessor covers them.
    from src.features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC
    numeric = numeric + ENGINEERED_NUMERIC
    categorical = categorical + ENGINEERED_CATEGORICAL
    print(f"  {len(X)} rows | churn rate {y.mean():.1%} | "
          f"{len(numeric)} numeric + {len(categorical)} categorical features")

    print("Running EDA ...")
    eda_stats = run_eda(X, y, f"{REPORTS}/eda")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    models = get_models()

    print(f"\nCross-validating {len(models)} models ({args.folds}-fold) ...")
    cv_rows = cv_compare(models, numeric, categorical, X_tr, y_tr, cv)
    plot_cv(cv_rows, f"{REPORTS}/cv_comparison.png")

    best_name = max(cv_rows, key=lambda n: cv_rows[n]["roc_auc"][0])
    print(f"\nBest by CV ROC-AUC: {best_name}")

    print("Hyperparameter tuning the best model ...")
    estimator, grid = models[best_name]
    pipe = make_pipeline(estimator, numeric, categorical)
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1)
    search.fit(X_tr, y_tr)
    print(f"  best params: {search.best_params_}")
    print(f"  best CV ROC-AUC: {search.best_score_:.4f}")

    print("Evaluating tuned model on held-out test set ...")
    test_metrics = evaluate(search.best_estimator_, X_te, y_te, REPORTS, best_name)
    print("  test:", {k: round(v, 4) for k, v in test_metrics.items()})

    # Persist final model + input schema.
    joblib.dump(search.best_estimator_, f"{MODELS}/churn_model.joblib")
    schema = build_schema(X, numeric=[c for c in column_types(X)[0]],
                          categorical=[c for c in column_types(X)[1]])
    schema["best_model"] = best_name
    with open(f"{MODELS}/schema.json", "w") as f:
        json.dump(schema, f, indent=2)

    with open(f"{REPORTS}/metrics.json", "w") as f:
        json.dump({
            "eda": eda_stats,
            "cv": {n: {k: list(v) for k, v in r.items()} for n, r in cv_rows.items()},
            "best_model": best_name,
            "best_params": search.best_params_,
            "test_metrics": test_metrics,
        }, f, indent=2)

    print(f"\nSaved model -> {MODELS}/churn_model.joblib")
    print(f"Reports & plots -> {REPORTS}/")


if __name__ == "__main__":
    main()
