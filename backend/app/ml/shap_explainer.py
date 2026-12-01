"""Genuine SHAP explainability for tabular models (LinearExplainer, TreeExplainer, KernelExplainer)."""

from typing import List, Optional
import numpy as np
import shap


def _predict_proba_fn(model):
    if hasattr(model, "predict_proba"):
        return model.predict_proba
    raise ValueError("Model does not expose predict_proba")


def compute_global_shap(
    model,
    model_type: str,
    X_background: np.ndarray,
    feature_names: List[str],
    max_samples: int = 40,
    top_k: int = 15,
) -> dict:
    """Computes genuine global SHAP feature importance across sampled records."""
    n_bg = min(len(X_background), max_samples)
    sample = X_background[:n_bg]
    explainer_used = "KernelExplainer"

    if model_type == "logistic_regression":
        explainer = shap.LinearExplainer(model, sample)
        sv = explainer.shap_values(sample)
        explainer_used = "LinearExplainer"
    elif model_type == "gradient_boosting":
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(sample)
            explainer_used = "TreeExplainer"
        except Exception:
            bg_summary = shap.kmeans(sample, min(15, n_bg))
            explainer = shap.KernelExplainer(_predict_proba_fn(model), bg_summary)
            sv = explainer.shap_values(sample[:20], nsamples=40)
            explainer_used = "KernelExplainer"
    else:
        bg_summary = shap.kmeans(sample, min(15, n_bg))
        explainer = shap.KernelExplainer(_predict_proba_fn(model), bg_summary)
        sv = explainer.shap_values(sample[:20], nsamples=40)
        explainer_used = "KernelExplainer"

    # Normalize shape to (n_samples, n_features) mean |SHAP| across classes
    if isinstance(sv, list):
        mean_abs = np.mean([np.abs(arr).mean(axis=0) for arr in sv], axis=0)
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            mean_abs = np.abs(arr).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(arr).mean(axis=0)

    total = float(np.sum(mean_abs)) or 1.0
    ranked = sorted(
        [
            {
                "feature": fname,
                "mean_abs_shap": round(float(val), 6),
                "importance_pct": round(float(val / total * 100.0), 2),
            }
            for fname, val in zip(feature_names, mean_abs)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )[:top_k]

    return {
        "explainer": explainer_used,
        "samples_evaluated": int(len(sample) if explainer_used != "KernelExplainer" else min(20, n_bg)),
        "global_importance": ranked,
        "disclaimer": "SHAP values measure statistical feature contributions to model output, not causal relationships.",
    }


def compute_local_shap(
    model,
    model_type: str,
    x_instance: np.ndarray,
    X_background: np.ndarray,
    feature_names: List[str],
    target_class: Optional[int] = None,
    top_k: int = 12,
) -> dict:
    """Computes genuine local SHAP contributions for a single prediction."""
    if x_instance.ndim == 1:
        x_instance = x_instance.reshape(1, -1)

    probs = _predict_proba_fn(model)(x_instance)[0]
    pred_class = int(np.argmax(probs)) if target_class is None else int(target_class)

    n_bg = min(len(X_background), 40)
    bg = X_background[:n_bg]
    explainer_used = "KernelExplainer"

    if model_type == "logistic_regression":
        explainer = shap.LinearExplainer(model, bg)
        sv = explainer.shap_values(x_instance)
        explainer_used = "LinearExplainer"
    elif model_type == "gradient_boosting":
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(x_instance)
            explainer_used = "TreeExplainer"
        except Exception:
            bg_summary = shap.kmeans(bg, min(15, n_bg))
            explainer = shap.KernelExplainer(_predict_proba_fn(model), bg_summary)
            sv = explainer.shap_values(x_instance, nsamples=60)
            explainer_used = "KernelExplainer"
    else:
        bg_summary = shap.kmeans(bg, min(15, n_bg))
        explainer = shap.KernelExplainer(_predict_proba_fn(model), bg_summary)
        sv = explainer.shap_values(x_instance, nsamples=60)
        explainer_used = "KernelExplainer"

    if isinstance(sv, list):
        cls_sv = np.asarray(sv[pred_class])[0]
    else:
        arr = np.asarray(sv)
        if arr.ndim == 3:
            cls_sv = arr[0, :, pred_class]
        else:
            cls_sv = arr[0]

    contributions = sorted(
        [
            {
                "feature": fname,
                "shap_value": round(float(val), 6),
                "direction": "increases_risk" if val >= 0 else "decreases_risk",
            }
            for fname, val in zip(feature_names, cls_sv)
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )[:top_k]

    return {
        "explainer": explainer_used,
        "explained_class_index": pred_class,
        "contributions": contributions,
        "disclaimer": "Local SHAP attribution explains model output relative to the background distribution, not causality.",
    }
