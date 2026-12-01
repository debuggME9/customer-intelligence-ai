import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import plotly.express as px
from config import DB_PATH, REPORT_DIR
from src.customer_iq.storage import read_table

st.set_page_config(page_title="CustomerIQ", page_icon="📊", layout="wide")
st.title("CustomerIQ")
st.caption("AI-powered customer intelligence | Local analytics and prediction workspace")

metrics_path = REPORT_DIR / "training_metrics.json"
if not DB_PATH.exists() or not metrics_path.exists():
    st.warning("No trained model results found yet. Follow the README instructions to train the models first.")
    st.code("python train.py --input data/raw/online_retail_II.xlsx")
    st.info("For a software smoke test, use: python train.py --input data/sample/demo_transactions.csv --demo")
    st.stop()

import json
metrics = json.loads(metrics_path.read_text())
segments = read_table(DB_PATH, "customer_segments")
churn = read_table(DB_PATH, "churn_predictions")
clv = read_table(DB_PATH, "clv_predictions")
data = segments.merge(churn, on="Customer ID", suffixes=("_segment", "_churn")).merge(
    clv, on="Customer ID", suffixes=("", "_clv"))

pages = ["Executive Overview", "Customer Segmentation", "Churn Intelligence",
         "Lifetime Value", "Model Performance"]
page = st.sidebar.radio("Navigate", pages)

if page == "Executive Overview":
    st.subheader("Executive Overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Customers scored", f"{data['Customer ID'].nunique():,}")
    c2.metric("High churn risk", f"{(data['risk_category']=='High').sum():,}")
    c3.metric("Average predicted 90-day revenue", f"{data['predicted_clv_90'].mean():,.2f}")
    c4.metric("Total predicted 90-day revenue", f"{data['predicted_clv_90'].sum():,.2f}")
    left,right = st.columns(2)
    with left:
        fig = px.pie(data, names="segment_name", title="Customer segment distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(data, x="churn_probability", nbins=25, title="Churn probability distribution")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data.head(25), use_container_width=True)

elif page == "Customer Segmentation":
    st.subheader("Customer Segmentation")
    fig = px.scatter(data, x="recency", y="monetary", color="segment_name",
                     size="frequency", hover_data=["Customer ID"],
                     title="RFM customer map")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data.groupby("segment_name").agg(
        customers=("Customer ID","nunique"), avg_recency=("recency","mean"),
        avg_frequency=("frequency","mean"), avg_monetary=("monetary","mean")
    ).reset_index(), use_container_width=True)

elif page == "Churn Intelligence":
    st.subheader("Churn Intelligence")
    risk = st.multiselect("Risk category", ["Low","Medium","High"], default=["High","Medium","Low"])
    view = data[data.risk_category.isin(risk)].sort_values("churn_probability", ascending=False)
    st.dataframe(view[["Customer ID","churn_probability","risk_category","segment_name"]],
                 use_container_width=True)
    st.caption("Risk bands are illustrative thresholds. Tune thresholds against business costs and validation data.")

elif page == "Lifetime Value":
    st.subheader("90-day Customer Revenue Forecast")
    st.metric("Average predicted revenue", f"{data.predicted_clv_90.mean():,.2f}")
    fig = px.histogram(data, x="predicted_clv_90", nbins=30, title="Predicted 90-day revenue distribution")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data.sort_values("predicted_clv_90", ascending=False).head(100),
                 use_container_width=True)

elif page == "Model Performance":
    st.subheader("Model Performance")
    st.json(metrics)
    st.info("Metrics are generated from the chronological held-out test snapshot. Interpret them alongside class balance and dataset limitations.")

st.sidebar.divider()
st.sidebar.caption("CustomerIQ | Local prototype | No customer data is uploaded")
