"""Model loading, prediction, batch prediction, and SHAP explainability service."""

import hashlib
import io
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
import torch
from sqlalchemy.orm import Session

from ..core.exceptions import AppError, NotFoundError
from ..core.metrics import PREDICTIONS_TOTAL
from ..db.models import Dataset, ModelRecord, Prediction
from ..ml.haka import HAKAModel
from ..ml.kan import StandaloneKAN
from ..ml.preprocessing import REVERSE_LABEL_MAPPING, clean_and_validate_dataframe, parse_hour_column, prepare_stratified_splits
from ..ml.shap_explainer import compute_global_shap, compute_local_shap
from ..storage.factory import get_storage
from .dataset_service import load_dataset_dataframe
from .shap_reasoning_service import build_shap_reasoning_report


TABULAR_TYPES = ("haka", "standalone_kan", "gradient_boosting", "logistic_regression", "majority")


def load_registered_model_and_preprocessor(model_rec: ModelRecord):
    storage = get_storage()
    art_bytes = storage.get_bytes(model_rec.artifact_path)
    prep_bytes = storage.get_bytes(model_rec.preprocessing_path) if model_rec.preprocessing_path else None
    prep_bundle = joblib.load(io.BytesIO(prep_bytes)) if prep_bytes else None

    if prep_bundle is not None:
        prep_bundle["preprocessing_sha256"] = hashlib.sha256(prep_bytes).hexdigest()

    if model_rec.model_type in ("logistic_regression", "gradient_boosting", "majority"):
        model = joblib.load(io.BytesIO(art_bytes))
    elif model_rec.model_type in ("standalone_kan", "haka", "haka_no_autoencoder", "haka_no_attention", "haka_no_kan"):
        ckpt = torch.load(io.BytesIO(art_bytes), map_location="cpu", weights_only=True)
        kwargs = ckpt["init_kwargs"]
        if model_rec.model_type == "standalone_kan":
            model = StandaloneKAN(**kwargs)
        else:
            model = HAKAModel(**kwargs)
        state_dict = ckpt["state_dict"].copy()
        embedding_key = "attention.feature_pos_embed"
        if isinstance(model, HAKAModel):
            expected_state = model.state_dict()
            if embedding_key in expected_state and embedding_key not in state_dict:
                state_dict[embedding_key] = torch.zeros_like(
                    expected_state[embedding_key]
                )
        model.load_state_dict(state_dict, strict=True)
        model.eval()
    else:
        raise AppError(f"Unsupported tabular model type: {model_rec.model_type}", status_code=400)

    return model, prep_bundle


def resolve_model_record(db: Session, model_id: Optional[str] = None, model_type: Optional[str] = None) -> ModelRecord:
    q = db.query(ModelRecord).filter(ModelRecord.status == "ACTIVE")
    if model_id:
        rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
        if not rec:
            raise NotFoundError("Model not found")
        return rec
    selected_type = model_type or "haka"
    rec = q.filter(ModelRecord.model_type == selected_type).order_by(ModelRecord.version.desc()).first()
    if not rec:
        raise NotFoundError(f"No active model of type {selected_type}")
    return rec


def _features_to_dataframe(features: Dict[str, Any], raw_feature_cols: List[str], numeric_cols: List[str]) -> pd.DataFrame:
    normalized = {str(k).strip().lower(): v for k, v in features.items()}
    if any(not pd.api.types.is_scalar(value) for value in normalized.values()):
        raise AppError("Feature values must be scalar", status_code=422)
    binary_values = {"yes": 1, "no": 0, "true": 1, "false": 0}
    for name in ("traffic_signal", "is_weekend", "is_peak_hour"):
        value = normalized.get(name)
        if name in numeric_cols and isinstance(value, str):
            normalized[name] = binary_values.get(value.strip().casefold(), value)
    df_tmp = parse_hour_column(pd.DataFrame([normalized]))
    norm_enriched = df_tmp.iloc[0].to_dict()
    row = {}
    for col in raw_feature_cols:
        val = norm_enriched.get(col, np.nan)
        if col in numeric_cols:
            try:
                row[col] = float(val) if pd.notna(val) and val != "" else np.nan
            except (TypeError, ValueError):
                row[col] = np.nan
        else:
            row[col] = str(val) if pd.notna(val) and val != "" else np.nan
    return pd.DataFrame([row])


def prepare_prediction_input(features, prep_bundle, fields=None):
    df_in = _features_to_dataframe(
        features,
        prep_bundle["raw_feature_cols"],
        prep_bundle["numeric_cols"],
    )
    if fields is None:
        fields = feature_schema(prep_bundle)
    normalized = {str(key).strip().lower(): value for key, value in features.items()}
    available = [field for field in fields if not pd.isna(normalized.get(field["name"], df_in.iloc[0].get(field["name"], np.nan)))]
    if not available or any(field["required"] and field not in available for field in fields):
        raise AppError("Missing required model inputs or no compatible feature values", status_code=422)
    warnings = []
    for field in fields:
        name = field["name"]
        value = df_in.iloc[0].get(name)
        if field["type"] == "number" and name in normalized and pd.notna(normalized[name]) and normalized[name] != "":
            if pd.isna(value) or not np.isfinite(value):
                raise AppError(f"{name} must be a finite number", status_code=422)
        if name == "hour" and pd.notna(value) and not 0 <= value < 24:
            raise AppError("hour must be between 0 and 23", status_code=422)
        if field["categories"] and pd.notna(value) and value not in field["categories"]:
            warnings.append(f"Unknown category for {name}")
    if len(available) < len(fields):
        warnings.append(f"Feature coverage {len(available)}/{len(fields)}; missing values use the frozen preprocessing policy")
    return df_in, fields, warnings


def persist_prediction(
    db, user_id, rec, prep_bundle, features,
    fields, warnings, pred_label, prob_dict,
    explanation, reasoning_report, source_context=None, *, commit=True,
):
    warnings.append("Probabilities are model estimates and calibration has not been verified for these inputs.")
    explanation["lineage"] = {
        "model_id": rec.id, "model_version": rec.version, "dataset_version_id": rec.dataset_version_id,
        "preprocessing_sha256": prep_bundle["preprocessing_sha256"], "schema": fields,
        "training_datasets": rec.configuration.get("datasets", []),
        **(source_context or {}),
    }
    explanation["raw_features"] = features
    pred_row = Prediction(
        model_id=rec.id,
        model_name=f"{rec.name} (v{rec.version})",
        input_data=features,
        predicted_class=pred_label,
        probabilities=prob_dict,
        explanation_data=explanation,
        created_by=user_id,
    )
    db.add(pred_row)
    if commit:
        db.commit()
        db.refresh(pred_row)
    else:
        db.flush()
    PREDICTIONS_TOTAL.labels(kind="tabular").inc()

    return {
        "prediction_id": pred_row.id,
        "model_id": rec.id,
        "model_name": rec.name,
        "model_version": rec.version,
        "warnings": warnings,
        "model_type": rec.model_type,
        "predicted_severity": pred_label,
        "probabilities": prob_dict,
        "explanation": explanation,
        "reasoning_report": reasoning_report,
        "created_at": pred_row.created_at,
    }


def predict_single(
    db: Session,
    user_id: Optional[str],
    features: Dict[str, Any],
    model_id: Optional[str] = None,
    model_type: Optional[str] = "haka",
    include_shap: bool = True,
    loaded=None,
    explainer=None,
    target_class=None,
    source_context=None,
    explanation_cache=None,
    shap_budget=64,
) -> dict:
    rec = resolve_model_record(db, model_id=model_id, model_type=model_type)
    model, prep_bundle = loaded or load_registered_model_and_preprocessor(rec)
    if not prep_bundle:
        raise AppError("Model preprocessing artifact missing", status_code=500)

    df_in, fields, warnings = prepare_prediction_input(features, prep_bundle)
    X_proc = prep_bundle["preprocessor"].transform(df_in).astype(np.float32)
    probs = model.predict_proba(X_proc)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = REVERSE_LABEL_MAPPING[pred_idx]
    explained_label = REVERSE_LABEL_MAPPING[target_class] if target_class is not None else pred_label
    prob_dict = {REVERSE_LABEL_MAPPING[i]: float(probs[i]) for i in range(3)}

    explanation = {}
    reasoning_report = {}
    if include_shap and prep_bundle.get("background_sample") is not None:
        cache_key = (X_proc.tobytes(), pred_idx if target_class is None else target_class)
        cached = explanation_cache.get(cache_key) if explanation_cache is not None else None
        if cached is not None:
            explanation = dict(cached)
        else:
            explanation = compute_local_shap(
                model=model,
                model_type=rec.model_type,
                x_instance=X_proc[0],
                X_background=prep_bundle["background_sample"],
                feature_names=prep_bundle["feature_names"],
                target_class=pred_idx if target_class is None else target_class,
                explainer=explainer,
                groups=feature_groups(prep_bundle),
                budget=shap_budget,
            )
            if explanation_cache is not None:
                if len(explanation_cache) >= 128:
                    explanation_cache.pop(next(iter(explanation_cache)))
                explanation_cache[cache_key] = dict(explanation)
        reasoning_report = build_shap_reasoning_report(
            model_name=rec.name,
            model_type=rec.model_type,
            model_version=f"v{rec.version}",
            explainer=explanation.get("explainer", "KernelExplainer"),
            predicted_severity=explained_label,
            probabilities=prob_dict,
            contributions=explanation.get("all_contributions", explanation.get("contributions", [])),
            raw_features=features,
            is_global=False,
        )
        explanation["reasoning_report"] = reasoning_report

    return persist_prediction(
        db, user_id, rec, prep_bundle, features,
        fields, warnings, pred_label, prob_dict,
        explanation, reasoning_report, source_context,
    )


def explain_global_for_model(db: Session, model_id: Optional[str], model_type: str) -> dict:
    rec = resolve_model_record(db, model_id=model_id, model_type=model_type)
    model, prep_bundle = load_registered_model_and_preprocessor(rec)
    if not prep_bundle or prep_bundle.get("background_sample") is None:
        raise AppError("Background distribution sample missing for SHAP", status_code=400)
    res = compute_global_shap(
        model=model,
        model_type=rec.model_type,
        X_background=prep_bundle["background_sample"],
        feature_names=prep_bundle["feature_names"],
    )
    res["model_id"] = rec.id
    res["model_version"] = rec.version
    res["datasets"] = rec.configuration.get("datasets", [])
    res["preprocessing_sha256"] = prep_bundle["preprocessing_sha256"]
    res["model_name"] = rec.name
    res["model_type"] = rec.model_type
    res["reasoning_report"] = build_shap_reasoning_report(
        model_name=rec.name,
        model_type=rec.model_type,
        model_version=f"v{rec.version}",
        explainer=res.get("explainer", "KernelExplainer"),
        predicted_severity=None,
        probabilities=None,
        contributions=res.get("global_importance", []),
        raw_features=None,
        is_global=True,
    )
    return res


DERIVED_FEATURES = {
    "hour_sin": "hour", "hour_cos": "hour", "is_night": "hour",
    "is_weekend": "day_of_week", "multi_vehicle": "number_of_vehicles_involved",
}


def feature_groups(bundle):
    columns = sorted(bundle["raw_feature_cols"], key=len, reverse=True)
    groups = {}
    for encoded in bundle["feature_names"]:
        name = encoded.split("__", 1)[-1]
        raw = next((column for column in columns if name == column or name.startswith(column + "_")), name)
        groups[encoded] = DERIVED_FEATURES.get(raw, raw)
    return groups


def feature_schema(bundle):
    if bundle.get("raw_schema"):
        return bundle["raw_schema"]
    preprocessor = bundle["preprocessor"]
    categorical = bundle.get("categorical_cols", [])
    categories = {}
    if categorical:
        encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
        categories = {name: [str(value) for value in values] for name, values in zip(categorical, encoder.categories_)}
    names = list(dict.fromkeys(DERIVED_FEATURES.get(name, name) for name in bundle["raw_feature_cols"]))
    return [
        {"name": name, "type": "number" if name in bundle["numeric_cols"] or name == "hour" else "string",
         "categories": categories.get(name, []), "required": False, "unit": "hour" if name == "hour" else None}
        for name in names
    ]
