"""Model 1 (Logistic Regression) and Model 2 (HistGradientBoostingClassifier)."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def build_logistic_regression(random_seed: int = 42, c_reg: float = 1.0) -> LogisticRegression:
    return LogisticRegression(
        C=c_reg,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=random_seed,
    )


def build_gradient_boosting(
    random_seed: int = 42,
    learning_rate: float = 0.08,
    max_iter: int = 250,
    max_depth: int | None = None,
) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_depth=max_depth,
        min_samples_leaf=15,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        random_state=random_seed,
    )
