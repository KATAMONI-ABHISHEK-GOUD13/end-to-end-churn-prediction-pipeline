"""The three candidate models, each wrapped in a SMOTE pipeline.

Imbalance (~27% churn) is handled with **SMOTE inside the pipeline**. Placing it
in an ``imblearn`` Pipeline is what makes cross-validation honest: SMOTE only
ever sees the training fold, never the held-out fold, so the reported scores are
not inflated by synthetic samples leaking into validation.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .features import FeatureEngineer, build_preprocessor

SEED = 42


def make_pipeline(estimator, numeric, categorical) -> ImbPipeline:
    return ImbPipeline([
        ("engineer", FeatureEngineer()),
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", estimator),
    ])


def get_models() -> dict:
    """name -> (estimator, hyperparameter grid for tuning)."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0],
                "model__penalty": ["l2"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=SEED),
            {
                "model__learning_rate": [0.05, 0.1],
                "model__max_iter": [200, 400],
                "model__max_leaf_nodes": [15, 31, 63],
            },
        ),
    }
