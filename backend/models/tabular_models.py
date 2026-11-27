"""
Unified Tabular Models Suite for Road Accident Severity Prediction.

Encompasses the 4 Benchmark Models:
1. Logistic Regression (Linear baseline with class balancing)
2. Gradient Boosting (Non-linear ensemble using HistGradientBoostingClassifier; NO Random Forest)
3. Standalone Kolmogorov-Arnold Network (KAN with learnable B-splines)
4. Proposed Hybrid Attention–KAN–Autoencoder (HAKA)
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from .kan import StandaloneKAN
from .haka import HAKAModel


class LogisticRegressionBaseline:
    """Model 1: Multiclass Logistic Regression Baseline."""
    def __init__(self, random_state: int = 42):
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state
        )
        self.name = "Logistic Regression"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class GradientBoostingBenchmark:
    """Model 2: Genuine Scikit-learn Gradient Boosting Classifier (NOT Random Forest)."""
    def __init__(self, random_state: int = 42):
        self.model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_depth=8,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state
        )
        self.name = "Gradient Boosting"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class StandaloneKANWrapper:
    """Model 3: Standalone Kolmogorov-Arnold Network (KAN)."""
    def __init__(self, input_dim: int, num_classes: int = 3, hidden_dims: list = None, random_state: int = 42):
        torch.manual_seed(random_state)
        self.model = StandaloneKAN(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims or [32, 16]
        )
        self.name = "Standalone KAN"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, epochs: int = 12, batch_size: int = 128, lr: float = 0.002, class_weights: torch.Tensor = None):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        self.model.train()
        for epoch in range(epochs):
            for bx, by in loader:
                optimizer.zero_grad()
                logits = self.model(bx)
                loss = nn.functional.cross_entropy(logits, by, weight=class_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
        self.model.eval()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
