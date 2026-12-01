# Architecture

UCI transactions -> validation/cleaning -> rolling customer snapshots -> feature engineering ->
K-Means segmentation + churn classifier + 90-day revenue regressor -> evaluation ->
SQLite prediction store -> Streamlit local dashboard.

Training is run separately with `python train.py`; the dashboard reads persisted predictions and metrics.
