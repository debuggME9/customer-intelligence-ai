import pandas as pd
from src.customer_iq.data import clean_transactions

def test_clean_transactions_removes_cancelled_and_invalid_rows():
    df = pd.DataFrame({
        "Invoice": ["100", "C101", "102"],
        "StockCode": ["A", "A", "B"],
        "Description": ["x", "x", "y"],
        "Quantity": [2, 1, -1],
        "InvoiceDate": ["2011-01-01", "2011-01-02", "2011-01-03"],
        "Price": [5, 5, 4],
        "Customer ID": [1, 1, 2],
        "Country": ["UK", "UK", "UK"]
    })
    clean, summary = clean_transactions(df)
    assert len(clean) == 1
    assert clean.iloc[0]["Revenue"] == 10
    assert summary["valid_customers"] == 1
