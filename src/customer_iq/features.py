import numpy as np
import pandas as pd

def make_snapshot(transactions: pd.DataFrame, cutoff: pd.Timestamp,
                  observation_days: int = 365, outcome_days: int = 90):
    """Create customer features from past window and labels from future window."""
    cutoff = pd.Timestamp(cutoff)
    history_start = cutoff - pd.Timedelta(days=observation_days)
    future_end = cutoff + pd.Timedelta(days=outcome_days)
    hist = transactions[(transactions.InvoiceDate > history_start) &
                        (transactions.InvoiceDate <= cutoff)].copy()
    future = transactions[(transactions.InvoiceDate > cutoff) &
                          (transactions.InvoiceDate <= future_end)].copy()
    if hist.empty:
        return pd.DataFrame()

    grouped = hist.groupby("Customer ID")
    features = grouped.agg(
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        avg_order_value=("Revenue", "mean"),
        total_quantity=("Quantity", "sum"),
        product_diversity=("StockCode", "nunique"),
        country=("Country", "last"),
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
    ).reset_index()
    features["recency"] = (cutoff - features["last_purchase"]).dt.days
    features["customer_tenure_days"] = (cutoff - features["first_purchase"]).dt.days.clip(lower=0)
    # Purchase regularity from inter-invoice gaps; one-order customers get a neutral value.
    gaps = (hist.sort_values("InvoiceDate")
            .groupby("Customer ID")["InvoiceDate"]
            .apply(lambda s: s.drop_duplicates().sort_values().diff().dt.days.mean()))
    features["avg_days_between_orders"] = features["Customer ID"].map(gaps).fillna(observation_days)
    future_agg = future.groupby("Customer ID").agg(
        future_revenue=("Revenue", "sum"),
        future_orders=("Invoice", "nunique")
    )
    features = features.join(future_agg, on="Customer ID")
    features[["future_revenue", "future_orders"]] = features[
        ["future_revenue", "future_orders"]].fillna(0)
    features["churned"] = (features["future_orders"] == 0).astype(int)
    features["snapshot_date"] = cutoff
    features["future_end"] = future_end
    return features.replace([np.inf, -np.inf], np.nan)

def build_snapshots(transactions: pd.DataFrame, observation_days=365,
                    outcome_days=90, step_days=90, max_snapshots=12):
    """Build chronologically ordered rolling snapshots with fully observed outcomes."""
    start = transactions["InvoiceDate"].min().normalize() + pd.Timedelta(days=observation_days)
    last_allowed = transactions["InvoiceDate"].max().normalize() - pd.Timedelta(days=outcome_days)
    dates = list(pd.date_range(start, last_allowed, freq=f"{step_days}D"))
    if not dates:
        raise ValueError("Not enough date coverage for the requested observation and outcome windows.")
    dates = dates[-max_snapshots:]
    frames = [make_snapshot(transactions, d, observation_days, outcome_days) for d in dates]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise ValueError("No customer snapshots could be created.")
    return pd.concat(frames, ignore_index=True)
