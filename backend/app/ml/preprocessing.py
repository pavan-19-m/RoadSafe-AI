"""Tabular preprocessing pipeline with strict leakage prevention and 70/15/15 stratified splitting."""

import hashlib

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LABEL_MAPPING: Dict[str, int] = {
    "minor": 0,
    "slight injury": 0,
    "slight": 0,
    "serious": 1,
    "serious injury": 1,
    "major": 1,
    "fatal": 2,
    "fatal injury": 2,
}

REVERSE_LABEL_MAPPING: Dict[int, str] = {
    0: "Minor",
    1: "Serious",
    2: "Fatal",
}

CLASS_NAMES: List[str] = ["Minor", "Serious", "Fatal"]

LEAKAGE_COLUMNS = {
    "accident_id",
    "id",
    "casualties",
    "number_of_casualties",
    "casualty_severity",
    "casualty_class",
    "sex_of_casualty",
    "age_band_of_casualty",
    "work_of_casuality",
    "fitness_of_casuality",
    "risk_score",
    "cause",
    "cause_of_accident",
    "target",
}


def parse_hour_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "hour" not in df.columns and "time" in df.columns:
        parsed = pd.to_datetime(df["time"].astype(str), format="%H:%M:%S", errors="coerce")
        fallback = pd.to_datetime(df["time"].astype(str), format="%H:%M", errors="coerce")
        hours = parsed.fillna(fallback).dt.hour
        df["hour"] = hours
    if "hour" in df.columns:
        h_num = pd.to_numeric(df["hour"], errors="coerce").fillna(12.0)
        df["hour_sin"] = np.sin(2.0 * np.pi * h_num / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * h_num / 24.0)
        df["is_night"] = ((h_num < 6) | (h_num >= 20)).astype(float)
    if "day_of_week" in df.columns:
        df["is_weekend"] = df["day_of_week"].astype(str).str.strip().isin(["Saturday", "Sunday"]).astype(float)
    if "number_of_vehicles_involved" in df.columns:
        v_num = pd.to_numeric(df["number_of_vehicles_involved"], errors="coerce").fillna(1.0)
        df["multi_vehicle"] = (v_num >= 2).astype(float)
    return df


def clean_and_validate_dataframe(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    selected_features: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, dict]:
    raw = df.copy()
    raw.columns = [str(c).strip().lower() for c in raw.columns]

    initial_rows = len(raw)
    duplicates_count = int(raw.duplicated().sum())
    missing_per_col = {k: int(v) for k, v in raw.isnull().sum().to_dict().items()}
    leakage_detected = [c for c in raw.columns if c in LEAKAGE_COLUMNS]

    # Locate target column
    resolved_target = target_column.strip().lower() if target_column else None
    if not resolved_target or resolved_target not in raw.columns:
        for cand in ("accident_severity", "severity", "target"):
            if cand in raw.columns:
                resolved_target = cand
                break
    if not resolved_target or resolved_target not in raw.columns:
        raise ValueError("Target column 'accident_severity' not found in dataset.")

    df_clean = raw.drop_duplicates().copy()
    df_clean = parse_hour_column(df_clean)

    raw_labels = df_clean[resolved_target].astype(str).str.strip().str.lower()
    valid_mask = raw_labels.isin(LABEL_MAPPING.keys())
    dropped_invalid = int((~valid_mask).sum())
    if valid_mask.sum() == 0:
        raise ValueError(
            "No supported severity labels found. Expected Minor/Slight Injury, Serious/Serious Injury, or Fatal/Fatal injury."
        )
    df_clean = df_clean[valid_mask].copy()
    df_clean["__target__"] = raw_labels[valid_mask].map(LABEL_MAPPING).astype(int)

    # Determine valid predictive features (excluding target and leakage)
    excluded = set(LEAKAGE_COLUMNS) | {resolved_target, "__target__", "time", "date"}
    if selected_features:
        feature_cols = [
            f.strip().lower()
            for f in selected_features
            if f.strip().lower() in df_clean.columns and f.strip().lower() not in excluded
        ]
    else:
        feature_cols = [c for c in df_clean.columns if c not in excluded]

    if not feature_cols:
        raise ValueError("No valid non-leakage predictive features remain in dataset.")

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    class_dist = {
        REVERSE_LABEL_MAPPING[k]: int(v)
        for k, v in df_clean["__target__"].value_counts().sort_index().items()
    }

    report = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(df_clean),
        "duplicates_removed": duplicates_count,
        "invalid_target_rows_dropped": dropped_invalid,
        "target_column": resolved_target,
        "leakage_columns_excluded": leakage_detected,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "selected_features": feature_cols,
        "missing_per_column": missing_per_col,
        "class_distribution": class_dist,
    }
    return df_clean, report


@dataclass
class PreparedSplits:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]
    raw_feature_cols: List[str]
    numeric_cols: List[str]
    categorical_cols: List[str]
    split_summary: dict


def split_records(df_clean, numeric_cols, categorical_cols, random_seed, group_matching_features):
    raw_cols = numeric_cols + categorical_cols
    X_df = df_clean[raw_cols].copy()
    for c in categorical_cols:
        X_df[c] = X_df[c].map(lambda value: str(value) if pd.notna(value) else np.nan).astype(object)
    y = df_clean["__target__"].to_numpy(dtype=np.int64)

    counts = {label: int((y == index).sum()) for index, label in REVERSE_LABEL_MAPPING.items()}
    if min(counts.values()) < 3:
        raise ValueError(f"Training needs at least 3 usable rows per severity after cleaning and deduplication. Found {counts}. Check target mapping or add compatible labelled data.")
    groups = pd.util.hash_pandas_object(X_df, index=False).to_numpy()
    strategy = "stratified_70_15_15"
    if group_matching_features and len(np.unique(groups)) < len(groups):
        folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=random_seed)
        held_out = [indices for _, indices in folds.split(X_df, y, groups)]
        compatible = [indices for indices in held_out if set(y[indices]) == {0, 1, 2}]
        if len(compatible) < 2:
            raise ValueError("Insufficient independent predictor groups to put every class in validation and test")
        val_idx, test_idx = compatible[:2]
        train_idx = np.setdiff1d(np.arange(len(y)), np.concatenate([val_idx, test_idx]))
        if set(y[train_idx]) != {0, 1, 2}:
            raise ValueError("Grouped training split does not contain every severity class")
        X_train_df, X_val_df, X_test_df = (X_df.iloc[indices] for indices in (train_idx, val_idx, test_idx))
        y_train, y_val, y_test = (y[indices] for indices in (train_idx, val_idx, test_idx))
        strategy = "stratified_group_folds_5_1_1"
    else:
        try:
            X_train_df, X_temp_df, y_train, y_temp = train_test_split(
                X_df, y, test_size=0.30, random_state=random_seed, stratify=y
            )
            X_val_df, X_test_df, y_val, y_test = train_test_split(
                X_temp_df, y_temp, test_size=0.50, random_state=random_seed, stratify=y_temp
            )
            if any(set(labels) != {0, 1, 2} for labels in (y_train, y_val, y_test)):
                raise ValueError("Standard split would omit a rare severity")
        except ValueError:
            rng = np.random.default_rng(random_seed)
            train_rows, validation_rows, test_rows = [], [], []
            for label in REVERSE_LABEL_MAPPING:
                indices = rng.permutation(np.flatnonzero(y == label))
                holdout = max(1, round(len(indices) * 0.15))
                validation_rows.extend(indices[:holdout])
                test_rows.extend(indices[holdout:2 * holdout])
                train_rows.extend(indices[2 * holdout:])
            train_idx, val_idx, test_idx = map(rng.permutation, (train_rows, validation_rows, test_rows))
            X_train_df, X_val_df, X_test_df = (X_df.iloc[indices] for indices in (train_idx, val_idx, test_idx))
            y_train, y_val, y_test = (y[indices] for indices in (train_idx, val_idx, test_idx))
            strategy = "stratified_70_15_15_minimum_per_class"
    for name, labels in (("training", y_train), ("validation", y_val), ("test", y_test)):
        if set(labels) != {0, 1, 2}:
            raise ValueError(f"The {name} split lacks at least one severity class. Combined usable counts: {counts}. Add examples of the rare class.")
    return X_train_df, X_val_df, X_test_df, y_train, y_val, y_test, strategy

def prepare_stratified_splits(
    df_clean: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    random_seed: int = 42,
    group_matching_features: bool = False,
) -> PreparedSplits:
    """
    Stratified 70% Train / 15% Validation / 15% Test split BEFORE fitting preprocessing.
    """
    raw_cols = numeric_cols + categorical_cols
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test, strategy = split_records(
        df_clean, numeric_cols, categorical_cols, random_seed, group_matching_features,
    )
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        min_frequency=0.002,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)

    feature_names = list(preprocessor.get_feature_names_out())
    split_summary = {
        "strategy": strategy,
        "random_seed": random_seed,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "source_row_indexes_sha256": {
            name: hashlib.sha256(np.sort(frame.index.to_numpy(dtype="<i8")).tobytes()).hexdigest()
            for name, frame in (("train", X_train_df), ("validation", X_val_df), ("test", X_test_df))
        },
        "class_counts": {
            name: {label: int((values == index).sum()) for index, label in REVERSE_LABEL_MAPPING.items()}
            for name, values in (("train", y_train), ("validation", y_val), ("test", y_test))
        },
        "preprocessed_dim": int(X_train.shape[1]),
    }

    return PreparedSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_names=feature_names,
        raw_feature_cols=raw_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        split_summary=split_summary,
    )
