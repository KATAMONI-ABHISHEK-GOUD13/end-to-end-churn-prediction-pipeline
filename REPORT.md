# REPORT — Telco Customer Churn pipeline

This documents every major decision in the pipeline: the data choices, the
features, why the chosen model was selected, how class imbalance was handled, and
what I would improve with more time. All numbers are reproducible with
`python train.py --data data/telco_churn.csv`.

## 1. Dataset & problem framing

- **Dataset:** IBM Telco Customer Churn — 7,043 customers, 20 features.
- **Target:** `Churn` (Yes/No) → binary classification.
- **Class balance:** 26.5% churn vs 73.5% retained — meaningfully imbalanced, so
  accuracy alone is misleading (predicting "no churn" for everyone scores 73.5%).
  Primary metric is therefore **ROC-AUC**, with recall watched closely because the
  business cost of missing a churner (lost customer) outweighs a false alarm
  (an unnecessary retention offer).

## 2. Data cleaning decisions

- **`TotalCharges` was text with 11 blank strings.** Every blank belongs to a
  customer with `tenure == 0` (never billed). I coerced the column to numeric and
  set those blanks to **0** rather than dropping the rows or imputing a median —
  0 is the truthful value for a customer who has not been charged yet.
- **`SeniorCitizen` was 0/1** but is a flag, not a quantity. I mapped it to
  Yes/No so it is one-hot encoded with the other categoricals instead of being
  scaled as a number.
- **`customerID` dropped** — a unique identifier carries no signal and would risk
  leakage.

## 3. Feature engineering

Implemented as an sklearn transformer (`FeatureEngineer`) so the same logic runs
at training and inference time with zero train/serve skew. Added:

- **`num_services`** — count of add-on services a customer uses. Captures how
  "embedded" they are in the ecosystem; lightly-bundled customers churn more.
- **`charges_per_tenure`** — `TotalCharges / (tenure + 1)`. Separates high
  monthly spenders from customers whose total is high simply because they have
  stayed a long time.
- **`tenure_group`** — buckets (0–12, 12–24, 24–48, 48–60, 60+). Churn is heavily
  front-loaded; binning makes that non-linearity available to the linear model.
- **`is_new_customer`** — flag for `tenure ≤ 3`, the highest-risk window.

Preprocessing: median-impute + standard-scale numerics; most-frequent-impute +
one-hot encode (with `handle_unknown="ignore"`) categoricals.

## 4. Handling class imbalance

I used **SMOTE**, placed *inside* an `imblearn` pipeline. This matters: SMOTE is
applied only to each training fold during cross-validation, never to the
validation fold, so the reported scores are not inflated by synthetic data
leaking into evaluation. (Class weights were considered as a lighter alternative;
SMOTE gave a better recall/AUC balance here.)

## 5. Models compared (5-fold stratified CV)

| Model | CV ROC-AUC | CV F1 |
|-------|:----------:|:-----:|
| **Logistic Regression** | **0.847** | **0.630** |
| Hist Gradient Boosting | 0.832 | 0.591 |
| Random Forest | 0.822 | 0.575 |

**Selection rationale:** Logistic Regression won on both ROC-AUC and F1, and it
is the simplest, fastest, and most interpretable of the three — coefficients map
directly to churn drivers, which the business can act on. On this dataset the
signal is largely linear (contract type, tenure, monthly charges), so the tree
ensembles' extra capacity mostly added variance rather than accuracy. Choosing
the simpler model that also scores best is an easy call.

## 6. Hyperparameter tuning & final evaluation

`GridSearchCV` over `C` and penalty selected **`C = 0.01`** (strong
regularisation), nudging CV ROC-AUC to 0.848. On the untouched 20% test set:

| Metric | Score |
|--------|:-----:|
| ROC-AUC | 0.844 |
| PR-AUC | 0.652 |
| Recall (churn) | 0.789 |
| Precision (churn) | 0.511 |
| F1 | 0.620 |
| Accuracy | 0.744 |

**Reading this:** the model catches **~79% of customers who actually churn**, at
the cost of precision ~0.51 (about half the flagged customers would have stayed).
For a retention use-case that is the right trade — a retention offer is cheap
relative to losing a customer, so high recall is desirable. The decision
threshold can be tuned on the PR curve if the cost ratio changes.

## 7. Key EDA findings

- **Contract type dominates:** month-to-month churn is **42.7%** vs **2.8%** for
  two-year contracts.
- **Tenure is strongly protective:** churn is concentrated in the first months.
- **Higher monthly charges** (often fiber-optic customers) correlate with churn.

## 8. What I would improve

- **Threshold optimisation** tied to actual retention-offer cost vs customer
  lifetime value, instead of the default 0.5.
- **Probability calibration** (`CalibratedClassifierCV`) so the predicted
  percentages are reliable for prioritising outreach.
- **More models / stacking** — try XGBoost/LightGBM and a calibrated ensemble.
- **Explainability** — SHAP values per prediction so retention teams see *why* a
  customer is flagged.
- **Drift monitoring** in production, since pricing and competitor offers shift
  churn behaviour over time.
