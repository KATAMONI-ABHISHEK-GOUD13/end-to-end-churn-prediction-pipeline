# Dataset

**IBM Telco Customer Churn** — 7,043 customers, 20 features, target `Churn`.

The CSV (`telco_churn.csv`) ships with the repo for convenience. Original sources:

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- IBM sample data mirror: https://github.com/IBM/telco-customer-churn-on-icp4d

## Known real-world quirks (handled in `src/data.py`)

- `TotalCharges` is stored as **text** and has **11 blank values** — all for
  customers with `tenure == 0` (never billed). These are coerced to numeric and
  set to 0.
- `SeniorCitizen` is encoded **0/1**; it is treated as a categorical flag.
- `customerID` is dropped (identifier, no predictive value).
