def shap_summary(model, X, max_samples=500):
    """Return a SHAP explanation object when SHAP is installed; otherwise fail clearly."""
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("Install SHAP with `pip install shap` to use explanations.") from exc
    sample = X.head(max_samples)
    # TreeExplainer handles supported tree estimators; generic fallback uses permutation.
    try:
        explainer = shap.Explainer(model, sample)
        return explainer(sample)
    except Exception:
        explainer = shap.Explainer(model.predict, sample)
        return explainer(sample)
