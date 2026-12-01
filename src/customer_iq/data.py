from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "Price", "Customer ID", "Country"
}

def load_transactions(path: str | Path) -> pd.DataFrame:
    """Load CSV or Excel. For Excel, combine all sheets with matching columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None)
        usable = [frame for frame in sheets.values() if len(frame.columns) > 0]
        df = pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()
    else:
        raise ValueError("Supported formats are CSV, XLSX and XLS.")

    # UCI uses these exact headings; strip accidental whitespace.
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {"UnitPrice": "Price", "CustomerID": "Customer ID"}
    df = df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df

def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return valid purchase rows and a transparent cleaning summary."""
    data = df.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data["Customer ID"] = pd.to_numeric(data["Customer ID"], errors="coerce")
    summary = {
        "input_rows": int(len(data)),
        "missing_customer_rows": int(data["Customer ID"].isna().sum()),
        "invalid_date_rows": int(data["InvoiceDate"].isna().sum()),
        "cancelled_invoice_rows": int(data["Invoice"].astype(str).str.startswith("C", na=False).sum()),
        "non_positive_quantity_rows": int((data["Quantity"] <= 0).sum()),
        "non_positive_price_rows": int((data["Price"] <= 0).sum()),
    }
    data = data.dropna(subset=["Customer ID", "InvoiceDate", "Quantity", "Price", "Invoice"])
    data = data[~data["Invoice"].astype(str).str.startswith("C")]
    data = data[(data["Quantity"] > 0) & (data["Price"] > 0)]
    data["Customer ID"] = data["Customer ID"].astype("int64")
    data["Revenue"] = data["Quantity"] * data["Price"]
    data["Invoice"] = data["Invoice"].astype(str)
    data = data.drop_duplicates()
    summary["valid_purchase_rows"] = int(len(data))
    summary["valid_customers"] = int(data["Customer ID"].nunique())
    summary["date_min"] = str(data["InvoiceDate"].min()) if len(data) else None
    summary["date_max"] = str(data["InvoiceDate"].max()) if len(data) else None
    return data.sort_values("InvoiceDate"), summary
