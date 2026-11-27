"""
Complete Multi-Model Training Pipeline for RoadSafe.

Trains and evaluates:
1. Model 1: Logistic Regression
2. Model 2: Gradient Boosting (HistGradientBoostingClassifier)
3. Model 3: Standalone Kolmogorov-Arnold Network (KAN)
4. Model 4: Proposed Hybrid Attention–KAN–Autoencoder (HAKA)
5. Road Hazard Image CNN (RoadHazardCNN)

Ensures all tabular models are fitted on the exact same train split and evaluated on the exact same test split.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

from .data_processing import prepare_train_test_split, AccidentDataPreprocessor
from .models.tabular_models import (
    LogisticRegressionBaseline,
    GradientBoostingBenchmark,
    StandaloneKANWrapper
)
from .models.kan import StandaloneKAN
from .models.haka import HAKAModel
from .evaluation import evaluate_single_model, compare_all_four_models

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
os.makedirs(MODEL_DIR, exist_ok=True)

TRAINING_STATE = {
    "is_training": False,
    "current_model": "idle",
    "current_epoch": 0,
    "total_epochs": 0,
    "current_step": "idle",
    "history": [],
    "last_metrics": None,
    "error": None
}


def train_all_tabular_models(
    df: pd.DataFrame,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 0.001,
    random_state: int = 42
) -> dict:
    global TRAINING_STATE
    TRAINING_STATE["is_training"] = True
    TRAINING_STATE["current_step"] = "Executing stratified train/test split (80/20)..."
    TRAINING_STATE["history"] = []
    TRAINING_STATE["error"] = None

    try:
        # Step 1: Strict zero-leakage split and preprocessing
        X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_split(
            df, test_size=0.2, random_state=random_state
        )
        input_dim = X_train.shape[1]

        # Calculate class weights for imbalance mitigation
        classes = np.array([0, 1, 2])
        class_weights_np = compute_class_weight("balanced", classes=classes, y=y_train)
        class_weights = torch.tensor(class_weights_np, dtype=torch.float32)

        results = {}

        # -------------------------------------------------------------
        # MODEL 1: Logistic Regression Baseline
        # -------------------------------------------------------------
        TRAINING_STATE["current_model"] = "Logistic Regression"
        TRAINING_STATE["current_step"] = "Fitting Model 1: Multiclass Logistic Regression..."
        lr_model = LogisticRegressionBaseline(random_state=random_state)
        lr_model.fit(X_train, y_train)
        lr_preds = lr_model.predict(X_test)
        lr_probs = lr_model.predict_proba(X_test)
        results["Logistic Regression"] = evaluate_single_model(y_test, lr_preds, lr_probs, "Logistic Regression")
        joblib.dump(lr_model, os.path.join(MODEL_DIR, "logistic_regression.joblib"))

        # -------------------------------------------------------------
        # MODEL 2: Gradient Boosting Benchmark (NO Random Forest)
        # -------------------------------------------------------------
        TRAINING_STATE["current_model"] = "Gradient Boosting"
        TRAINING_STATE["current_step"] = "Fitting Model 2: HistGradientBoostingClassifier..."
        gb_model = GradientBoostingBenchmark(random_state=random_state)
        gb_model.fit(X_train, y_train)
        gb_preds = gb_model.predict(X_test)
        gb_probs = gb_model.predict_proba(X_test)
        results["Gradient Boosting"] = evaluate_single_model(y_test, gb_preds, gb_probs, "Gradient Boosting")
        joblib.dump(gb_model, os.path.join(MODEL_DIR, "gradient_boosting.joblib"))

        # -------------------------------------------------------------
        # MODEL 3: Standalone Kolmogorov-Arnold Network (KAN)
        # -------------------------------------------------------------
        TRAINING_STATE["current_model"] = "Standalone KAN"
        TRAINING_STATE["current_step"] = "Training Model 3: Standalone KAN with B-spline functions..."
        kan_model = StandaloneKANWrapper(input_dim=input_dim, num_classes=3, hidden_dims=[32, 16], random_state=random_state)
        kan_model.fit(X_train, y_train, epochs=max(8, epochs - 4), batch_size=batch_size, lr=lr * 1.5, class_weights=class_weights)
        kan_preds = kan_model.predict(X_test)
        kan_probs = kan_model.predict_proba(X_test)
        results["Standalone KAN"] = evaluate_single_model(y_test, kan_preds, kan_probs, "Standalone KAN")
        torch.save(kan_model.model.state_dict(), os.path.join(MODEL_DIR, "standalone_kan.pt"))

        # -------------------------------------------------------------
        # MODEL 4: Proposed Hybrid Attention–KAN–Autoencoder (HAKA)
        # -------------------------------------------------------------
        TRAINING_STATE["current_model"] = "Proposed HAKA"
        TRAINING_STATE["current_step"] = "Training Model 4: Proposed HAKA (Joint Reconstruction + CE loss)..."
        TRAINING_STATE["total_epochs"] = epochs

        haka = HAKAModel(input_dim=input_dim, num_classes=3, latent_dim=16, kan_hidden_dim=16, reconstruction_weight=0.15)
        optimizer = torch.optim.AdamW(haka.parameters(), lr=lr, weight_decay=1e-4)

        train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        val_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        haka_history = []
        for ep in range(1, epochs + 1):
            haka.train()
            train_loss = 0.0
            train_correct = 0
            n_samples = 0

            for bx, by in train_loader:
                optimizer.zero_grad()
                loss_dict = haka.compute_loss(bx, by, class_weights=class_weights)
                loss = loss_dict["total_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(haka.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item() * len(by)
                preds = torch.argmax(loss_dict["logits"], dim=-1)
                train_correct += (preds == by).sum().item()
                n_samples += len(by)

            # Validation pass
            haka.eval()
            val_loss = 0.0
            val_correct = 0
            v_samples = 0
            with torch.no_grad():
                for vx, vy in val_loader:
                    v_dict = haka.compute_loss(vx, vy, class_weights=class_weights)
                    val_loss += v_dict["total_loss"].item() * len(vy)
                    v_preds = torch.argmax(v_dict["logits"], dim=-1)
                    val_correct += (v_preds == vy).sum().item()
                    v_samples += len(vy)

            ep_rec = {
                "epoch": ep,
                "train_loss": round(train_loss / n_samples, 4),
                "train_acc": round(train_correct / n_samples, 4),
                "val_loss": round(val_loss / v_samples, 4),
                "val_acc": round(val_correct / v_samples, 4)
            }
            haka_history.append(ep_rec)
            TRAINING_STATE["current_epoch"] = ep
            TRAINING_STATE["history"] = haka_history

        # Evaluate HAKA
        haka.eval()
        with torch.no_grad():
            x_test_t = torch.tensor(X_test, dtype=torch.float32)
            outputs = haka(x_test_t)
            haka_preds = torch.argmax(outputs["logits"], dim=-1).cpu().numpy()
            haka_probs = outputs["probabilities"].cpu().numpy()

        results["Proposed HAKA"] = evaluate_single_model(y_test, haka_preds, haka_probs, "Proposed HAKA")

        # Save HAKA checkpoint and Preprocessor
        torch.save({
            "model_state_dict": haka.state_dict(),
            "input_dim": input_dim,
            "latent_dim": 16,
            "kan_hidden_dim": 16,
            "reconstruction_weight": 0.15,
            "feature_names": preprocessor.feature_names_out,
            "history": haka_history
        }, os.path.join(MODEL_DIR, "haka_model.pt"))
        preprocessor.save(os.path.join(MODEL_DIR, "preprocessor.joblib"))

        # Step 5: Side-by-side comparison of all 4 models
        comparison = compare_all_four_models(results)

        final_report = {
            "four_models_evaluation": results,
            "comparison": comparison,
            "haka_history": haka_history,
            "test_samples": len(X_test),
            "feature_names": preprocessor.feature_names_out,
            "timestamp": time.time()
        }

        with open(os.path.join(MODEL_DIR, "latest_metrics.json"), "w") as f:
            json.dump(final_report, f, indent=2)

        TRAINING_STATE["is_training"] = False
        TRAINING_STATE["last_metrics"] = final_report
        TRAINING_STATE["current_step"] = "All 4 tabular models successfully trained and benchmarked!"

        return final_report

    except Exception as e:
        TRAINING_STATE["is_training"] = False
        TRAINING_STATE["error"] = str(e)
        TRAINING_STATE["current_step"] = f"Error during training: {str(e)}"
        raise e


def load_model_by_name(model_name: str, preprocessor_path: str = None):
    prep_path = preprocessor_path or os.path.join(MODEL_DIR, "preprocessor.joblib")
    if not os.path.exists(prep_path):
        raise FileNotFoundError("Preprocessor not found. Please train models first.")
    preprocessor = AccidentDataPreprocessor.load(prep_path)

    m_name = model_name.lower().replace(" ", "_").replace("-", "_")
    if "logistic" in m_name:
        path = os.path.join(MODEL_DIR, "logistic_regression.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError("Logistic Regression model not found.")
        return joblib.load(path), preprocessor, "Logistic Regression"
    elif "gradient" in m_name or "boost" in m_name:
        path = os.path.join(MODEL_DIR, "gradient_boosting.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError("Gradient Boosting model not found.")
        return joblib.load(path), preprocessor, "Gradient Boosting"
    elif "standalone" in m_name or "kan" in m_name and "haka" not in m_name:
        path = os.path.join(MODEL_DIR, "standalone_kan.pt")
        if not os.path.exists(path):
            raise FileNotFoundError("Standalone KAN model not found.")
        state = torch.load(path, map_location="cpu", weights_only=False)
        kan = StandaloneKAN(input_dim=len(preprocessor.feature_names_out), num_classes=3)
        kan.load_state_dict(state)
        kan.eval()
        return kan, preprocessor, "Standalone KAN"
    else:
        # Default: Proposed HAKA
        path = os.path.join(MODEL_DIR, "haka_model.pt")
        if not os.path.exists(path):
            raise FileNotFoundError("HAKA model not found.")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        haka = HAKAModel(input_dim=ckpt["input_dim"], num_classes=3, latent_dim=ckpt["latent_dim"], kan_hidden_dim=ckpt["kan_hidden_dim"])
        haka.load_state_dict(ckpt["model_state_dict"])
        haka.eval()
        return haka, preprocessor, "Proposed HAKA"
