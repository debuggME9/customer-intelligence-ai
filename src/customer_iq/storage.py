import sqlite3
import json
from pathlib import Path
import pandas as pd

def save_results(db_path, segments=None, churn=None, clv=None, metrics=None):
    con = sqlite3.connect(db_path)
    try:
        if segments is not None:
            segments.to_sql("customer_segments", con, if_exists="replace", index=False)
        if churn is not None:
            churn.to_sql("churn_predictions", con, if_exists="replace", index=False)
        if clv is not None:
            clv.to_sql("clv_predictions", con, if_exists="replace", index=False)
        if metrics is not None:
            pd.DataFrame([{"model": k, "metrics_json": json.dumps(v)} for k, v in metrics.items()]) \
                .to_sql("model_metrics", con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()

def read_table(db_path, table):
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(f"SELECT * FROM {table}", con)
    finally:
        con.close()
