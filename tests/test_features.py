import pandas as pd
from src.customer_iq.features import make_snapshot

def test_snapshot_builds_future_targets():
    df = pd.DataFrame({
        "Invoice": ["1","2","3"], "StockCode": ["A","A","B"],
        "Description": ["a","a","b"], "Quantity": [1,1,1],
        "InvoiceDate": pd.to_datetime(["2020-01-10","2020-02-10","2020-04-10"]),
        "Price": [10,10,20], "Customer ID": [1,1,2],
        "Country": ["UK","UK","UK"], "Revenue": [10,10,20]
    })
    result = make_snapshot(df, pd.Timestamp("2020-03-01"), observation_days=60, outcome_days=60)
    assert 1 in result["Customer ID"].values
    row = result[result["Customer ID"] == 1].iloc[0]
    assert row["future_revenue"] == 0
    assert row["churned"] == 1
