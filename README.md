# End-to-End Churn Prediction Pipeline

A complete, production-style ML pipeline on a messy real-world dataset (IBM Telco
Customer Churn, 7,043 customers). It runs EDA, cleans the data, engineers
features, compares three models with cross-validation, handles class imbalance
with SMOTE, tunes the winner, and serves predictions through a CLI **and** an
optional web UI.

> **Runs on Python 3.10–3.14.** This task uses only scikit-learn /
> imbalanced-learn — no TensorFlow — so there are no version-compatibility
> headaches.

## Pipeline at a glance

```
load + clean ─► EDA ─► feature engineering ─► 5-fold CV over 3 models
                                                      │
                                            pick best (ROC-AUC)
                                                      │
                                    GridSearchCV hyperparameter tuning
                                                      │
                              evaluate on held-out test set ─► save model
```

## Results

Three models compared with 5-fold stratified cross-validation:

| Model | CV ROC-AUC | CV F1 |
|-------|:----------:|:-----:|
| **Logistic Regression** (selected) | **0.847** | **0.630** |
| Hist Gradient Boosting | 0.832 | 0.591 |
| Random Forest | 0.822 | 0.575 |

Tuned final model on the held-out test set: **ROC-AUC 0.844**, **recall 0.79**
(catches ~79% of real churners). Full rationale in **[REPORT.md](REPORT.md)**.

![CV comparison](reports/cv_comparison.png)

| Confusion matrix | ROC curve |
|---|---|
| ![cm](reports/confusion_matrix.png) | ![roc](reports/roc_curve.png) |

EDA figures live in [`reports/eda/`](reports/eda) — the headline being
month-to-month contracts churning at 42.7% vs 2.8% for two-year contracts.

## Setup

```bash
git clone https://github.com/KATAMONI-ABHISHEK-GOUD13/end-to-end-churn-prediction-pipeline.git
cd end-to-end-churn-prediction-pipeline

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Trained model and schema files are not included in the repository. Run training below before using prediction or the web UI.


### Train (regenerates all plots, metrics, and the saved model)
```bash
python train.py --data data/telco_churn.csv
```
Outputs: `models/churn_model.joblib`, `models/schema.json`, and everything under
`reports/` (EDA, CV comparison, confusion matrix, ROC & PR curves,
`metrics.json`).

### Predict — CLI
```bash
# Interactive: prompts for each field, Enter accepts the default
python predict.py

# Built-in example (a high-risk new customer)
python predict.py --example

# From a JSON file (only the fields you set; the rest use sensible defaults)
python predict.py --input customer.json
```
Example output:
```
============================================
  Churn probability : 91.0%
  Prediction        : WILL CHURN
  Risk band         : HIGH
============================================
```

### Predict — web UI (optional)
```bash
pip install flask
python app.py        # open http://127.0.0.1:5000
```
A simple form where you enter customer details and get a churn probability.

## Project layout

```
azentrix-fullstack-task2/
├── train.py            # full pipeline: EDA -> CV -> tune -> evaluate -> save
├── predict.py          # CLI inference
├── app.py              # optional Flask web UI
├── REPORT.md           # every major decision, documented
├── src/
│   ├── data.py         # load + clean (TotalCharges, SeniorCitizen, etc.)
│   ├── features.py     # FeatureEngineer transformer + preprocessing
│   ├── models.py       # 3 SMOTE pipelines + hyperparameter grids
│   ├── eda.py          # EDA plots
│   └── evaluate.py     # metrics + confusion/ROC/PR plots
├── data/               # telco_churn.csv + source notes
├── models/             # saved model + input schema (generated)
└── reports/            # plots + metrics.json (generated)
```

## Demo video

📹 **Loom walkthrough:** _<paste your Loom link here>_

## Dataset

IBM Telco Customer Churn — see [data/README.md](data/README.md) for the source.
The pipeline handles the dataset's real-world quirks (text-typed `TotalCharges`
with blanks, mis-typed flags) automatically.
