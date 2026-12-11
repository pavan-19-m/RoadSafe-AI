"""Unified training orchestrator for all 4 tabular models with strict Train/Val/Test separation."""

import io
import time
from typing import Callable, Optional
import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight

from .evaluator import evaluate_majority_baseline, evaluate_predictions
from .haka import HAKAModel
from .kan import StandaloneKAN
from .preprocessing import PreparedSplits
from .tabular_models import build_gradient_boosting, build_logistic_regression


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_class_weight_tensor(y_train: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present, y=y_train)
    full = np.ones(num_classes, dtype=np.float32)
    for cls_idx, w in zip(present, weights):
        full[int(cls_idx)] = float(w)
    # Dampen extreme inverse-frequency weights with sqrt so minority classes do not collapse majority precision
    full = np.sqrt(full)
    return torch.tensor(full, dtype=torch.float32)


def serialize_joblib(obj) -> bytes:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return buf.getvalue()


def serialize_torch_checkpoint(payload: dict) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def train_single_tabular_model(
    model_type: str,
    splits: PreparedSplits,
    config: dict,
    progress_cb: Optional[Callable[[float, str, Optional[dict]], None]] = None,
    external=None,
    validation_only: bool = False,
) -> dict:
    """
    Trains one of: logistic_regression, gradient_boosting, standalone_kan, haka.
    Uses Train for fitting, Val for early stopping / monitoring, and Test ONLY once at final evaluation.
    """
    seed = int(config.get("random_seed", 42))
    _set_seed(seed)
    t0 = time.perf_counter()

    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val
    X_test, y_test = splits.X_test, splits.y_test
    input_dim = X_train.shape[1]
    haka_family = model_type == "haka" or model_type.startswith("haka_no_")
    ablation = model_type.removeprefix("haka_no_") if model_type.startswith("haka_no_") else None
    epoch_history = []

    if model_type in ("majority", "random_forest"):
        model = DummyClassifier(strategy="most_frequent") if model_type == "majority" else RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=seed, n_jobs=1,
        )
        model.fit(X_train, y_train)
        test_metrics = evaluate_predictions(y_test, model.predict(X_test))
        test_metrics["val_macro_f1"] = evaluate_predictions(y_val, model.predict(X_val))["macro_f1"]
        artifact_bytes = serialize_joblib(model)
        display_name = "Majority Baseline" if model_type == "majority" else "Random Forest"
        architecture = type(model).__name__

    elif model_type == "logistic_regression":
        if progress_cb:
            progress_cb(0.2, "Fitting Logistic Regression (balanced multiclass)...", None)
        t_fit = time.perf_counter()
        model = build_logistic_regression(random_seed=seed, c_reg=float(config.get("c_reg", 1.0)))
        model.fit(X_train, y_train)
        train_time = round(time.perf_counter() - t_fit, 4)

        val_pred = model.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_pred)
        t_inf = time.perf_counter()
        test_proba = model.predict_proba(X_test)
        test_pred = np.argmax(test_proba, axis=-1)
        inf_ms = round((time.perf_counter() - t_inf) * 1000.0 / max(len(X_test), 1), 5)

        test_metrics = evaluate_predictions(y_test, test_pred, y_proba=test_proba)
        test_metrics["val_macro_f1"] = val_metrics["macro_f1"]
        test_metrics["training_time_sec"] = train_time
        test_metrics["inference_time_ms_per_sample"] = inf_ms
        test_metrics["parameter_count"] = int(model.coef_.size + model.intercept_.size)
        test_metrics["majority_baseline"] = evaluate_majority_baseline(y_train, y_test)
        artifact_bytes = serialize_joblib(model)
        architecture = "Multiclass LogisticRegression (L-BFGS, balanced)"
        display_name = "Logistic Regression"

    elif model_type == "gradient_boosting":
        if progress_cb:
            progress_cb(0.2, "Fitting HistGradientBoostingClassifier...", None)
        t_fit = time.perf_counter()
        model = build_gradient_boosting(
            random_seed=seed,
            learning_rate=float(config.get("gb_learning_rate", 0.08)),
            max_iter=int(config.get("gb_max_iter", 150)),
            max_depth=int(config.get("gb_max_depth", 6)),
        )
        model.fit(X_train, y_train)
        train_time = round(time.perf_counter() - t_fit, 4)

        val_pred = model.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_pred)
        t_inf = time.perf_counter()
        test_proba = model.predict_proba(X_test)
        test_pred = np.argmax(test_proba, axis=-1)
        inf_ms = round((time.perf_counter() - t_inf) * 1000.0 / max(len(X_test), 1), 5)

        test_metrics = evaluate_predictions(y_test, test_pred, y_proba=test_proba)
        test_metrics["val_macro_f1"] = val_metrics["macro_f1"]
        test_metrics["training_time_sec"] = train_time
        test_metrics["inference_time_ms_per_sample"] = inf_ms
        test_metrics["parameter_count"] = int(getattr(model, "n_iter_", 0))
        test_metrics["majority_baseline"] = evaluate_majority_baseline(y_train, y_test)
        artifact_bytes = serialize_joblib(model)
        architecture = "HistGradientBoostingClassifier (sklearn)"
        display_name = "Gradient Boosting"

    elif model_type == "standalone_kan" or haka_family:
        epochs = int(config.get("epochs", 12))
        batch_size = int(config.get("batch_size", 128))
        lr = float(config.get("learning_rate", 0.001))
        patience = int(config.get("early_stopping_patience", 4))
        grid_size = int(config.get("grid_size", 5))
        kan_hidden_dim = int(config.get("kan_hidden_dim", 16))
        latent_dim = int(config.get("latent_dim", 16))
        rec_weight = float(config.get("reconstruction_weight", 0.15))

        class_weights = _compute_class_weight_tensor(y_train, num_classes=3) if config.get("imbalance", "weighted") == "weighted" else None
        imbalance = config.get("imbalance", "weighted")
        sampler = None
        if imbalance == "balanced_sampling":
            weights = 1.0 / np.bincount(y_train)[y_train]
            sampler = WeightedRandomSampler(weights, len(y_train), generator=torch.Generator().manual_seed(seed))
        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
        )
        X_val_t = torch.tensor(X_val)
        y_val_t = torch.tensor(y_val)

        if model_type == "standalone_kan":
            model = StandaloneKAN(
                input_dim=input_dim,
                num_classes=3,
                hidden_dim=kan_hidden_dim,
                grid_size=grid_size,
            )
            architecture = f"StandaloneKAN (B-Spline grid={grid_size}, hidden={kan_hidden_dim})"
            display_name = "Standalone KAN"
        else:
            model = HAKAModel(
                input_dim=input_dim,
                num_classes=3,
                latent_dim=latent_dim,
                kan_hidden_dim=kan_hidden_dim,
                grid_size=grid_size,
                reconstruction_weight=rec_weight,
                ablation=ablation,
            )
            architecture = f"HAKA (Autoencoder z={latent_dim} + Attention + KAN hidden={kan_hidden_dim})"
            display_name = f"HAKA without {ablation.upper()}" if ablation else "Proposed HAKA"
            if ablation:
                architecture = f"HAKA ablation: no {ablation}"

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        best_val_loss, best_macro_f1 = float("inf"), -1.0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve = 0

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss_sum = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                if imbalance == "focal":
                    output = model(xb)
                    logits = output["logits"] if haka_family else output
                    ce = F.cross_entropy(logits, yb, reduction="none")
                    loss = ((1 - torch.exp(-ce)).square() * ce).mean()
                    if haka_family and output["x_reconstructed"] is not None:
                        loss = loss + rec_weight * F.mse_loss(output["x_reconstructed"], xb)
                elif haka_family:
                    loss = model.compute_loss(xb, yb, class_weights=class_weights)["total_loss"]
                else:
                    loss = F.cross_entropy(model(xb), yb, weight=class_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                train_loss_sum += float(loss.item()) * len(xb)

            train_loss = train_loss_sum / len(X_train)
            scheduler.step()

            model.eval()
            with torch.no_grad():
                if haka_family:
                    val_out = model.compute_loss(X_val_t, y_val_t, class_weights=class_weights)
                    val_loss = float(val_out["total_loss"].item())
                    val_pred = torch.argmax(val_out["probabilities"], dim=-1).numpy()
                else:
                    val_logits = model(X_val_t)
                    val_loss = float(F.cross_entropy(val_logits, y_val_t, weight=class_weights).item())
                    val_pred = torch.argmax(val_logits, dim=-1).numpy()

            val_metrics = evaluate_predictions(y_val, val_pred)
            ep_record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
            epoch_history.append(ep_record)

            if (val_metrics["macro_f1"], -val_loss) > (best_macro_f1, -best_val_loss):
                best_macro_f1 = val_metrics["macro_f1"]
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if progress_cb:
                progress_cb(
                    0.1 + 0.8 * (epoch / epochs),
                    f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}",
                    ep_record,
                )

            if no_improve >= patience:
                break

        if validation_only:
            return {"val_macro_f1": best_macro_f1, "val_loss": best_val_loss}
        model.load_state_dict(best_state)
        t_inf = time.perf_counter()
        test_proba = model.predict_proba(X_test)
        test_pred = np.argmax(test_proba, axis=-1)
        inf_ms = round((time.perf_counter() - t_inf) * 1000.0 / max(len(X_test), 1), 5)

        test_metrics = evaluate_predictions(y_test, test_pred, y_proba=test_proba)
        test_metrics["best_val_loss"] = round(best_val_loss, 4)
        test_metrics["training_time_sec"] = round(time.perf_counter() - t0, 4)
        test_metrics["inference_time_ms_per_sample"] = inf_ms
        test_metrics["parameter_count"] = int(sum(p.numel() for p in model.parameters()))
        test_metrics["majority_baseline"] = evaluate_majority_baseline(y_train, y_test)

        ckpt = {
            "model_type": model_type,
            "state_dict": model.state_dict(),
            "init_kwargs": {
                "input_dim": input_dim,
                "num_classes": 3,
                "grid_size": grid_size,
                **(
                    {"hidden_dim": kan_hidden_dim}
                    if model_type == "standalone_kan"
                    else {
                        "latent_dim": latent_dim,
                        "kan_hidden_dim": kan_hidden_dim,
                        "reconstruction_weight": rec_weight,
                        "ablation": ablation,
                    }
                ),
            },
        }
        artifact_bytes = serialize_torch_checkpoint(ckpt)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    inference_start = time.perf_counter()
    model.predict(X_test)
    test_metrics["inference_duration_sec"] = time.perf_counter() - inference_start
    if external is not None:
        X_external, y_external = external
        test_metrics["external"] = evaluate_predictions(y_external, model.predict(X_external))
    duration = round(time.perf_counter() - t0, 3)
    if progress_cb:
        progress_cb(1.0, f"Completed {display_name} in {duration}s (Test Macro-F1={test_metrics['macro_f1']:.4f})", None)

    return {
        "model_type": model_type,
        "display_name": display_name,
        "architecture": architecture,
        "artifact_bytes": artifact_bytes,
        "artifact_ext": ".joblib" if model_type in ("logistic_regression", "gradient_boosting", "majority", "random_forest") else ".pt",
        "metrics": test_metrics,
        "epoch_history": epoch_history,
        "duration_sec": duration,
    }
