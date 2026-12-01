<<<<<<< HEAD
# CustomerIQ — AI-Powered Customer Intelligence & Lifetime Value Prediction

A local, portfolio-ready project combining customer analytics, unsupervised learning,
churn prediction, customer lifetime value (CLV) regression, explainability and a Streamlit dashboard.

## What is included

- Transaction cleaning and validation
- RFM/customer-level feature engineering
- K-Means customer segmentation
- Churn classification (Logistic Regression + Random Forest + XGBoost when installed)
- 90-day future revenue / CLV regression (Dummy baseline + Random Forest + XGBoost when installed)
- SHAP explanations (optional dependency)
- SQLite persistence
- Streamlit dashboard
- Pytest starter tests
- Small **synthetic demo dataset** to verify the application without downloading the full dataset

> The included demo data is synthetic and is only for testing the pipeline. Do not describe results from it as real-world findings.
> For meaningful model evaluation, download UCI Online Retail II and train on the real data.

## Dataset

Primary dataset: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

Download the Excel workbook from UCI and place it at:

`data/raw/online_retail_II.xlsx`

The workbook has two sheets. The loader combines both sheets when available.
The dataset is licensed CC BY 4.0; retain attribution to the UCI Machine Learning Repository.

## Requirements

- Python 3.10 or 3.11 recommended
- Windows, macOS or Linux
- NVIDIA GPU is optional. The core tree-based ML models run on CPU.
- GRU/deep-learning forecasting is intentionally not required for the core 1–2 month deliverable.

## Windows setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run the project

1. Put the UCI workbook at `data/raw/online_retail_II.xlsx`.
2. Train models:

```powershell
python train.py --input data/raw/online_retail_II.xlsx
```

3. Start the dashboard:

```powershell
streamlit run app/app.py
```

For a quick smoke test, use the bundled synthetic sample:

```powershell
python train.py --input data/sample/demo_transactions.csv --demo
streamlit run app/app.py
```

The `--demo` flag is a reminder that the output is for software testing only.

## Project modules

- `src/customer_iq/data.py`: loading, cleaning and validation
- `src/customer_iq/features.py`: RFM and rolling temporal snapshots
- `src/customer_iq/models.py`: clustering, churn and CLV training
- `src/customer_iq/storage.py`: SQLite persistence
- `src/customer_iq/explain.py`: optional SHAP support
- `train.py`: end-to-end model training entry point
- `app/app.py`: local dashboard

## Methodology and important limitations

### Revenue
`revenue = Quantity * UnitPrice`. Cancelled invoices (invoice numbers beginning with `C`) and non-positive quantities/prices are excluded from the purchase modelling table. Returns/cancellations are reported during cleaning rather than treated as purchases.

### Churn label
For each historical snapshot date, a customer is labelled churned if they make no valid purchase in the following 90 days. This is a project-defined inactivity proxy, not a verified business churn label.

### CLV target
The target is observed net purchase revenue during the 90 days after a snapshot date. It is a short-horizon revenue forecast, not a full contractual or lifetime value estimate.

### Leakage prevention
Features are calculated only from the 365 days before each snapshot. Targets use the following 90 days. Snapshot dates are split chronologically. Preprocessing is fitted on training data only.

### Evaluation
- Churn: F1, recall, ROC-AUC where defined, PR-AUC / average precision, confusion matrix.
- CLV: MAE, RMSE, R².
- Segmentation: silhouette score and business interpretation.
- Report actual metrics from your own run. Never invent accuracy figures.

## GitHub hygiene

Raw dataset files and large model artifacts are ignored by `.gitignore`. Commit source code, notebooks, documentation and small screenshots only. The sample dataset is synthetic.

## Suggested next improvements

- Add a properly validated GRU forecast after the core models are complete.
- Add threshold tuning based on business costs.
- Add customer cohort retention analysis.
- Add MLflow experiment tracking.
- Add user authentication only if the application genuinely requires it.
=======
# customer-intelligence-ai
>>>>>>> 00330ccbd770a324611820ff72d777df5a7336b1
