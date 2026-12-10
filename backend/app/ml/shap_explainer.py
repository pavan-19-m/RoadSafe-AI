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

    values = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    if values.ndim == 2:
        values = values[..., np.newaxis]
    mean_abs = np.abs(values).mean(axis=(0, 2))
    classes = {}
    if values.shape[2] == 3:
        for index, label in enumerate(("Minor", "Serious", "Fatal")):
            ranked_features = np.argsort(np.abs(values[:, :, index]).mean(axis=0))[::-1][:top_k]
            classes[label] = [
                {"feature": feature_names[column],
                 "mean_abs_shap": float(np.abs(values[:, column, index]).mean()),
                 "signed_samples": values[:, column, index].tolist()}
                for column in ranked_features
            ]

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
        "class_importance": classes,
        "output_space": "probability" if explainer_used == "KernelExplainer" else "raw_model_output",
        "disclaimer": "SHAP values measure statistical feature contributions to model output, not causal relationships.",
    }


def local_explainer(model, background):
    """Use the frozen model's training rows as the probability-space background."""
    return shap.KernelExplainer(_predict_proba_fn(model), background[:12])


def compute_local_shap(
    model, model_type, x_instance, X_background, feature_names, target_class=None,
    top_k=12, explainer=None, groups=None, budget=64,
):
    """Explain every class for one record, preserving signed additivity."""
    x_instance = np.asarray(x_instance).reshape(1, -1)
    probs = _predict_proba_fn(model)(x_instance)[0]
    selected = int(np.argmax(probs)) if target_class is None else target_class
    engine = explainer if explainer is not None else local_explainer(model, X_background)
    values = engine.shap_values(x_instance, nsamples=budget, l1_reg=0.0, silent=True)
    matrix = np.stack([value[0] for value in values], axis=1) if isinstance(values, list) else values[0]
    by_class = {}
    for index, prob in enumerate(probs):
        total = {}
        for name, value in zip(feature_names, matrix[:, index]):
            raw = groups.get(name, name) if groups else name
            total[raw] = total.get(raw, 0.0) + float(value)
        full = sorted([
            {"feature": name, "shap_value": value, "direction": "supports_class" if value >= 0 else "opposes_class"}
            for name, value in total.items()
        ], key=lambda item: abs(item["shap_value"]), reverse=True)
        base = float(engine.expected_value[index])
        residual = float(prob) - base - sum(total.values())
        if abs(residual) > 1e-4:
            raise ValueError("SHAP contributions failed the probability additivity check")
        displayed = full[:top_k]
        if len(full) > top_k:
            other = sum(item["shap_value"] for item in full[top_k:])
            displayed.append({"feature": "Other features", "shap_value": other,
                              "direction": "supports_class" if other >= 0 else "opposes_class"})
        by_class[index] = {
            "contributions": displayed, "all_contributions": full,
            "encoded_attributions": dict(zip(feature_names, map(float, matrix[:, index]))),
            "base_value": base, "model_output": float(prob), "additivity_residual": residual,
        }
    return {
        **by_class[selected], "classes": by_class, "explainer": "KernelExplainer",
        "explained_class_index": selected, "output_space": "probability",
        "feature_mapping": groups or {},
        "disclaimer": "SHAP describes model contributions relative to the training background. Contributions do not establish causation.",
    }
