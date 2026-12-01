import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.dummy import DummyRegressor
import joblib

FEATURES = ["recency", "frequency", "monetary", "avg_order_value",
            "total_quantity", "product_diversity", "customer_tenure_days",
            "avg_days_between_orders"]

def _numeric_frame(df):
    return df[FEATURES].replace([np.inf, -np.inf], np.nan)

def train_segmentation(snapshot: pd.DataFrame, out_dir):
    X = _numeric_frame(snapshot).copy()
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])
    Xs = prep.fit_transform(X)
    best = None
    for k in range(2, min(7, len(snapshot) - 1) + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(Xs)
        score = silhouette_score(Xs, labels) if len(set(labels)) > 1 else -1
        if best is None or score > best[0]:
            best = (score, model, labels)
    score, model, labels = best
    joblib.dump({"preprocessor": prep, "model": model, "features": FEATURES},
                f"{out_dir}/segmentation.joblib")
    result = snapshot[["Customer ID", "recency", "frequency", "monetary"]].copy()
    result["cluster_id"] = labels
    profiles = result.groupby("cluster_id")[["recency", "frequency", "monetary"]].mean()
    # Business labels are assigned by profile ranking, not arbitrary cluster number.
    order = profiles.sort_values(["monetary", "frequency"], ascending=False).index.tolist()
    names = ["Champions", "Loyal / High Value", "Potential Loyalists",
             "Regular Customers", "At Risk", "Low Activity"]
    mapping = {cluster: names[min(i, len(names)-1)] for i, cluster in enumerate(order)}
    result["segment_name"] = result["cluster_id"].map(mapping)
    result["silhouette_score"] = score
    return result, float(score)

def _time_split(df):
    dates = sorted(pd.to_datetime(df["snapshot_date"].unique()))
    if len(dates) >= 3:
        train_dates = dates[:-2]
        val_date = dates[-2]
        test_date = dates[-1]
        train = df[pd.to_datetime(df.snapshot_date).isin(train_dates)]
        val = df[pd.to_datetime(df.snapshot_date) == val_date]
        test = df[pd.to_datetime(df.snapshot_date) == test_date]
        if len(train) and len(val) and len(test):
            return train, val, test
    # Small/demo data fallback; chronological customer grouping is still not guaranteed.
    ordered = df.sort_values("snapshot_date")
    n = len(ordered)
    if n < 20:
        raise ValueError("Not enough snapshot rows for a meaningful model split. Use the full UCI dataset.")
    return ordered.iloc[:int(n*.7)], ordered.iloc[int(n*.7):int(n*.85)], ordered.iloc[int(n*.85):]

def train_churn(snapshots: pd.DataFrame, out_dir):
    data = snapshots.dropna(subset=["churned"]).copy()
    train, val, test = _time_split(data)
    Xtr, ytr = _numeric_frame(train), train["churned"].astype(int)
    Xte, yte = _numeric_frame(test), test["churned"].astype(int)
    candidates = {
        "logistic_regression": Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))]),
        "random_forest": Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=250, min_samples_leaf=3,
                                               class_weight="balanced", random_state=42, n_jobs=-1))])
    }
    try:
        from xgboost import XGBClassifier
        candidates["xgboost"] = Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("model", XGBClassifier(n_estimators=250, max_depth=4, learning_rate=.05,
                subsample=.85, colsample_bytree=.85, eval_metric="logloss",
                random_state=42, n_jobs=-1))])
    except ImportError:
        pass
    best_name, best_model, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(_numeric_frame(val))[:, 1]
        pred = (p >= .5).astype(int)
        score = f1_score(val["churned"], pred, zero_division=0)
        if score > best_f1:
            best_name, best_model, best_f1 = name, model, score
    probs = best_model.predict_proba(Xte)[:, 1]
    preds = (probs >= .5).astype(int)
    metrics = {
        "selected_model": best_name,
        "precision": float(precision_score(yte, preds, zero_division=0)),
        "recall": float(recall_score(yte, preds, zero_division=0)),
        "f1": float(f1_score(yte, preds, zero_division=0)),
        "average_precision": float(average_precision_score(yte, probs)) if yte.nunique() > 1 else None,
        "roc_auc": float(roc_auc_score(yte, probs)) if yte.nunique() > 1 else None,
        "test_rows": int(len(test)),
        "test_churn_rate": float(yte.mean())
    }
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name},
                f"{out_dir}/churn_model.joblib")
    return metrics, best_model

def train_clv(snapshots: pd.DataFrame, out_dir):
    data = snapshots.dropna(subset=["future_revenue"]).copy()
    train, val, test = _time_split(data)
    Xtr, ytr = _numeric_frame(train), train["future_revenue"].clip(lower=0)
    Xval, yval = _numeric_frame(val), val["future_revenue"].clip(lower=0)
    Xte, yte = _numeric_frame(test), test["future_revenue"].clip(lower=0)
    candidates = {
        "ridge": Pipeline([("imputer", SimpleImputer(strategy="median")),
                           ("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=250, min_samples_leaf=3,
                                             random_state=42, n_jobs=-1))])
    }
    try:
        from xgboost import XGBRegressor
        candidates["xgboost"] = Pipeline([("imputer", SimpleImputer(strategy="median")),
            ("model", XGBRegressor(n_estimators=300, max_depth=4, learning_rate=.04,
                subsample=.85, colsample_bytree=.85, objective="reg:squarederror",
                random_state=42, n_jobs=-1))])
    except ImportError:
        pass
    best_name, best_model, best_mae = None, None, float("inf")
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        pred = np.maximum(0, model.predict(Xval))
        score = mean_absolute_error(yval, pred)
        if score < best_mae:
            best_name, best_model, best_mae = name, model, score
    pred = np.maximum(0, best_model.predict(Xte))
    rmse = float(np.sqrt(mean_squared_error(yte, pred)))
    metrics = {"selected_model": best_name,
               "mae": float(mean_absolute_error(yte, pred)),
               "rmse": rmse, "r2": float(r2_score(yte, pred)) if len(yte) > 1 else None,
               "test_rows": int(len(test))}
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name},
                f"{out_dir}/clv_model.joblib")
    return metrics, best_model
