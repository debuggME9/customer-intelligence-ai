git --versionimport argparse, json
from pathlib import Path
import pandas as pd
from src.customer_iq.data import load_transactions, clean_transactions
from src.customer_iq.features import build_snapshots
from src.customer_iq.models import train_segmentation, train_churn, train_clv, FEATURES
from src.customer_iq.storage import save_results
from config import MODEL_DIR, REPORT_DIR, DB_PATH

def main():
    parser = argparse.ArgumentParser(description="Train CustomerIQ models.")
    parser.add_argument("--input", required=True, help="Path to UCI Excel workbook or compatible CSV.")
    parser.add_argument("--demo", action="store_true", help="Mark this run as synthetic demo data.")
    args = parser.parse_args()

    raw = load_transactions(args.input)
    tx, cleaning = clean_transactions(raw)
    if tx.empty:
        raise ValueError("No valid purchase transactions remain after cleaning.")
    tx.to_parquet("data/processed/clean_transactions.parquet", index=False)
    snapshots = build_snapshots(tx)
    snapshots.to_parquet("data/processed/customer_snapshots.parquet", index=False)

    # Segmentation is fitted on the latest fully observed feature snapshot.
    latest_date = snapshots["snapshot_date"].max()
    latest = snapshots[snapshots.snapshot_date == latest_date].copy()
    segments, silhouette = train_segmentation(latest, MODEL_DIR)

    churn_metrics, churn_model = train_churn(snapshots, MODEL_DIR)
    clv_metrics, clv_model = train_clv(snapshots, MODEL_DIR)

    Xlatest = latest[FEATURES]
    churn_prob = churn_model.predict_proba(Xlatest)[:, 1]
    clv_pred = clv_model.predict(Xlatest).clip(min=0)
    churn = latest[["Customer ID", "snapshot_date"]].copy()
    churn["churn_probability"] = churn_prob
    churn["risk_category"] = pd.cut(churn_prob, bins=[-0.001, .3, .6, 1.001],
                                    labels=["Low", "Medium", "High"]).astype(str)
    clv = latest[["Customer ID", "snapshot_date"]].copy()
    clv["predicted_clv_90"] = clv_pred

    metrics = {"cleaning": cleaning, "segmentation": {"silhouette_score": silhouette},
               "churn": churn_metrics, "clv": clv_metrics, "demo_mode": args.demo}
    save_results(DB_PATH, segments=segments, churn=churn, clv=clv, metrics=metrics)
    (REPORT_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))
    print(f"\nTraining complete. Dashboard database: {DB_PATH}")

if __name__ == "__main__":
    main()
