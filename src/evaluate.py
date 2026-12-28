"""Final-model evaluation: metrics + confusion matrix, ROC and PR curves."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate(model, X_test, y_test, out_dir: str, name: str) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
    }

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No churn", "Churn"], cmap="Blues", ax=ax
    )
    ax.set_title(f"{name} - confusion matrix")
    fig.tight_layout(); fig.savefig(f"{out_dir}/confusion_matrix.png", dpi=120); plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title(f"{name} - ROC curve"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/roc_curve.png", dpi=120); plt.close(fig)

    # Precision-Recall curve
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rec, prec, label=f"AP = {metrics['pr_auc']:.3f}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title(f"{name} - precision-recall"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out_dir}/pr_curve.png", dpi=120); plt.close(fig)

    return metrics
