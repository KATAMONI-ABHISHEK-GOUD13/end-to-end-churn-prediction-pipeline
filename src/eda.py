"""Exploratory data analysis. Saves a handful of decision-driving plots."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def run_eda(X: pd.DataFrame, y: pd.Series, out_dir: str) -> dict:
    """Generate EDA figures, return a small dict of summary stats for the report."""
    os.makedirs(out_dir, exist_ok=True)
    df = X.copy()
    df["Churn"] = y.map({0: "No", 1: "Yes"})

    # 1. Target balance
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.countplot(data=df, x="Churn", hue="Churn", palette="Set2", legend=False, ax=ax)
    ax.set_title("Churn class balance")
    fig.tight_layout(); fig.savefig(f"{out_dir}/01_class_balance.png", dpi=120); plt.close(fig)

    # 2. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(6, 4))
    rate = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()).sort_values()
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index, palette="flare", legend=False, ax=ax)
    ax.set_ylabel("churn rate"); ax.set_title("Churn rate by contract")
    fig.tight_layout(); fig.savefig(f"{out_dir}/02_churn_by_contract.png", dpi=120); plt.close(fig)

    # 3. Tenure distribution split by churn
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=30, palette="Set2",
                 element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title("Tenure distribution by churn")
    fig.tight_layout(); fig.savefig(f"{out_dir}/03_tenure_by_churn.png", dpi=120); plt.close(fig)

    # 4. Monthly charges split by churn
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, palette="Set2", ax=ax)
    ax.set_title("Monthly charges by churn")
    fig.tight_layout(); fig.savefig(f"{out_dir}/04_monthlycharges_by_churn.png", dpi=120); plt.close(fig)

    # 5. Correlation of numeric features
    num = df[["tenure", "MonthlyCharges", "TotalCharges"]].copy()
    num["Churn"] = y.values
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(num.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    ax.set_title("Numeric correlations")
    fig.tight_layout(); fig.savefig(f"{out_dir}/05_correlations.png", dpi=120); plt.close(fig)

    return {
        "n_rows": int(len(df)),
        "churn_rate": float((y == 1).mean()),
        "churn_rate_month_to_month": float(
            (df[df["Contract"] == "Month-to-month"]["Churn"] == "Yes").mean()
        ),
        "churn_rate_two_year": float(
            (df[df["Contract"] == "Two year"]["Churn"] == "Yes").mean()
        ),
    }
