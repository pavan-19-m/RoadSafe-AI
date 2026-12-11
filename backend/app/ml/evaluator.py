"""Model evaluation metrics on untouched held-out test set."""

from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from .preprocessing import CLASS_NAMES


def _compute_calibration_metrics(y_true: np.ndarray, y_proba: np.ndarray, num_classes: int, n_bins: int = 10) -> dict:
    """Computes multiclass Brier score and Expected Calibration Error (ECE)."""
    y_onehot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))

    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / max(n, 1)) * abs(bin_acc - bin_conf)
    return {
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    y_proba: Optional[np.ndarray] = None,
) -> dict:
    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = {}
    for idx, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    result = {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "test_samples": int(len(y_true)),
    }
    if y_proba is not None and len(y_proba) == len(y_true):
        result["calibration"] = _compute_calibration_metrics(y_true, y_proba, len(class_names))
    return result


def evaluate_majority_baseline(y_train: np.ndarray, y_test: np.ndarray, class_names: List[str] = CLASS_NAMES) -> dict:
    """Computes majority-class baseline metrics on the test set."""
    vals, counts = np.unique(y_train, return_counts=True)
    majority_cls = int(vals[int(np.argmax(counts))])
    y_pred = np.full(shape=len(y_test), fill_value=majority_cls, dtype=int)
    metrics = evaluate_predictions(y_test, y_pred, class_names=class_names)
    metrics["majority_class"] = class_names[majority_cls] if majority_cls < len(class_names) else str(majority_cls)
    return metrics
