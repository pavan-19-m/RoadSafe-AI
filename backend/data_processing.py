"""
Data Preprocessing, Cleaning, Quality Checks, and Leakage Prevention Module.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

LABEL_MAPPING = {
    "minor": 0,
    "serious": 1,
    "major": 1,
    "fatal": 2
}

REVERSE_LABEL_MAPPING = {
    0: "Minor",
    1: "Serious",
    2: "Fatal"
}

NUMERIC_FEATURES = [
    "hour",
    "vehicles_involved",
    "lanes",
    "temperature"
]

CATEGORICAL_FEATURES = [
    "road_type",
    "weather",
    "visibility",
    "lighting",
    "traffic_density",
    "day_of_week",
    "is_weekend",
    "traffic_signal",
    "is_peak_hour"
]

LEAKAGE_COLUMNS = [
    "accident_id",
    "casualties",
    "risk_score",
    "cause",
    "date",
    "time",
    "city",
    "state",
    "latitude",
    "longitude",
    "festival"
]


def derive_lighting_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "lighting" not in df.columns or df["lighting"].isnull().all():
        if "hour" in df.columns:
            def hour_to_lighting(h):
                try:
                    h = float(h)
                    if 6 <= h < 18:
                        return "daylight"
                    elif (18 <= h < 20) or (5 <= h < 6):
                        return "dusk_dawn"
                    else:
                        return "darkness"
                except:
                    return "daylight"
            df["lighting"] = df["hour"].apply(hour_to_lighting)
        else:
            df["lighting"] = "daylight"
    return df


def validate_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {
        "initial_rows": len(df),
        "initial_columns": len(df.columns),
        "columns": list(df.columns),
        "missing_per_column": df.isnull().sum().to_dict(),
        "duplicates_count": int(df.duplicated().sum()),
        "leakage_columns_detected": [col for col in LEAKAGE_COLUMNS if col in df.columns],
        "is_synthetic_demonstration": False
    }

    df_cleaned = df.drop_duplicates().copy()
    df_cleaned.columns = [c.strip().lower() for c in df_cleaned.columns]

    target_col = None
    for cand in ["accident_severity", "severity", "target"]:
        if cand in df_cleaned.columns:
            target_col = cand
            break

    if target_col is None:
        raise ValueError("Target column 'accident_severity' not found in dataset.")

    raw_labels = df_cleaned[target_col].astype(str).str.strip().str.lower()
    valid_mask = raw_labels.isin(LABEL_MAPPING.keys())
    invalid_count = (~valid_mask).sum()
    if invalid_count > 0:
        report["invalid_target_rows_dropped"] = int(invalid_count)
        df_cleaned = df_cleaned[valid_mask].copy()
        raw_labels = raw_labels[valid_mask]

    df_cleaned["target"] = raw_labels.map(LABEL_MAPPING)
    df_cleaned = derive_lighting_feature(df_cleaned)

    for col in NUMERIC_FEATURES:
        if col in df_cleaned.columns:
            df_cleaned[col] = pd.to_numeric(df_cleaned[col], errors="coerce")
            df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median() if not df_cleaned[col].dropna().empty else 0)
        else:
            df_cleaned[col] = 0

    for col in CATEGORICAL_FEATURES:
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].astype(str).str.strip().str.lower()
            df_cleaned[col] = df_cleaned[col].replace({"nan": "unknown", "none": "unknown", "": "unknown"})
        else:
            df_cleaned[col] = "unknown"

    severity_counts = df_cleaned["target"].value_counts().to_dict()
    report["severity_distribution"] = {
        REVERSE_LABEL_MAPPING[k]: count for k, count in severity_counts.items()
    }
    report["cleaned_rows"] = len(df_cleaned)

    return df_cleaned, report


class AccidentDataPreprocessor:
    def __init__(self):
        self.column_transformer = None
        self.feature_names_out = None
        self.numeric_features = NUMERIC_FEATURES
        self.categorical_features = CATEGORICAL_FEATURES
        self.is_fitted = False

    def fit(self, X_train: pd.DataFrame):
        self.column_transformer = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.numeric_features),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_features)
            ],
            remainder="drop"
        )
        self.column_transformer.fit(X_train)
        self.is_fitted = True

        num_names = self.numeric_features
        cat_encoder = self.column_transformer.named_transformers_["cat"]
        cat_names = list(cat_encoder.get_feature_names_out(self.categorical_features))
        self.feature_names_out = num_names + cat_names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted on training data before transform.")
        X_clean = derive_lighting_feature(X)
        for col in self.numeric_features:
            if col in X_clean.columns:
                X_clean[col] = pd.to_numeric(X_clean[col], errors="coerce").fillna(0)
            else:
                X_clean[col] = 0
        for col in self.categorical_features:
            if col in X_clean.columns:
                X_clean[col] = X_clean[col].astype(str).str.strip().str.lower()
            else:
                X_clean[col] = "unknown"
        return self.column_transformer.transform(X_clean).astype(np.float32)

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        self.fit(X_train)
        return self.transform(X_train)

    def prepare_features_and_target(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        df_cleaned, _ = validate_and_clean_data(df)
        feature_cols = [c for c in (self.numeric_features + self.categorical_features) if c in df_cleaned.columns]
        X = df_cleaned[feature_cols]
        y = df_cleaned["target"]
        return X, y

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str):
        return joblib.load(filepath)


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, AccidentDataPreprocessor]:
    df_cleaned, _ = validate_and_clean_data(df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df_cleaned[feature_cols]
    y = df_cleaned["target"].values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    preprocessor = AccidentDataPreprocessor()
    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    return X_train, X_test, y_train, y_test, preprocessor


def generate_synthetic_dataset(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)
    road_types = ["highway", "urban", "rural"]
    weathers = ["clear", "rain", "fog"]
    visibilities = ["high", "medium", "low"]
    traffic_densities = ["low", "medium", "high"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    rows = []
    for i in range(n_samples):
        r_type = np.random.choice(road_types, p=[0.35, 0.45, 0.20])
        weather = np.random.choice(weathers, p=[0.60, 0.25, 0.15])
        visibility = np.random.choice(visibilities, p=[0.55, 0.30, 0.15])
        density = np.random.choice(traffic_densities, p=[0.35, 0.40, 0.25])
        hour = int(np.random.choice(range(24)))
        day = np.random.choice(days)
        is_weekend = 1 if day in ["Saturday", "Sunday"] else 0
        is_peak = 1 if hour in [8, 9, 10, 17, 18, 19, 20] else 0
        lanes = int(np.random.choice([1, 2, 3, 4, 6], p=[0.15, 0.35, 0.25, 0.15, 0.10]))
        signal = int(np.random.choice([0, 1], p=[0.5, 0.5]))
        temp = float(np.round(np.random.normal(27, 6), 1))
        vehicles = int(np.random.choice([1, 2, 3, 4, 5], p=[0.30, 0.45, 0.15, 0.07, 0.03]))

        risk = 0.0
        if r_type == "highway":
            risk += 0.35
        elif r_type == "rural":
            risk += 0.20
        if weather in ["rain", "fog"]:
            risk += 0.30
        if visibility == "low":
            risk += 0.40
        elif visibility == "medium":
            risk += 0.15
        if hour < 5 or hour > 21:
            risk += 0.30
        if vehicles >= 3:
            risk += 0.35

        p_fatal = min(0.65, max(0.05, 0.10 + 0.35 * risk))
        p_serious = min(0.65, max(0.15, 0.25 + 0.25 * risk))
        p_minor = max(0.10, 1.0 - (p_fatal + p_serious))
        total_p = p_minor + p_serious + p_fatal
        probs = [p_minor / total_p, p_serious / total_p, p_fatal / total_p]

        severity = np.random.choice(["minor", "serious", "fatal"], p=probs)

        rows.append({
            "accident_id": f"SYN_{i:05d}",
            "road_type": r_type,
            "weather": weather,
            "visibility": visibility,
            "traffic_density": density,
            "hour": hour,
            "day_of_week": day,
            "is_weekend": is_weekend,
            "is_peak_hour": is_peak,
            "lanes": lanes,
            "traffic_signal": signal,
            "temperature": temp,
            "vehicles_involved": vehicles,
            "accident_severity": severity,
            "dataset_origin": "SYNTHETIC_DEMO"
        })

    return pd.DataFrame(rows)
