"""Model loading, prediction, batch prediction, and SHAP explainability service."""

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


def load_registered_model_and_preprocessor(model_rec: ModelRecord):
    storage = get_storage()
    art_bytes = storage.get_bytes(model_rec.artifact_path)
    prep_bytes = storage.get_bytes(model_rec.preprocessing_path) if model_rec.preprocessing_path else None
    prep_bundle = joblib.load(io.BytesIO(prep_bytes)) if prep_bytes else None

    if model_rec.model_type in ("logistic_regression", "gradient_boosting"):
        model = joblib.load(io.BytesIO(art_bytes))
    elif model_rec.model_type in ("standalone_kan", "haka"):
        ckpt = torch.load(io.BytesIO(art_bytes), map_location="cpu", weights_only=True)
        kwargs = ckpt["init_kwargs"]
        if model_rec.model_type == "standalone_kan":
            model = StandaloneKAN(**kwargs)
        else:
            model = HAKAModel(**kwargs)
        model.load_state_dict(ckpt["state_dict"])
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
    if model_type:
        rec = q.filter(ModelRecord.model_type == model_type).order_by(ModelRecord.version.desc()).first()
        if rec:
            return rec
    rec = q.filter(ModelRecord.model_type.in_(["logistic_regression", "gradient_boosting", "standalone_kan", "haka"])).order_by(ModelRecord.created_at.desc()).first()
    if not rec:
        raise NotFoundError("No trained tabular model is available in the registry")
    return rec


def _features_to_dataframe(features: Dict[str, Any], raw_feature_cols: List[str], numeric_cols: List[str]) -> pd.DataFrame:
    normalized = {str(k).strip().lower(): v for k, v in features.items()}
    df_tmp = parse_hour_column(pd.DataFrame([normalized]))
    norm_enriched = df_tmp.iloc[0].to_dict()
    row = {}
    for col in raw_feature_cols:
        val = norm_enriched.get(col, np.nan)
        if col in numeric_cols:
            try:
                row[col] = float(val) if val not in (None, "") else np.nan
            except (TypeError, ValueError):
                row[col] = np.nan
        else:
            row[col] = str(val) if val not in (None, "") else np.nan
    return pd.DataFrame([row])


def predict_single(
    db: Session,
    user_id: Optional[str],
    features: Dict[str, Any],
    model_id: Optional[str] = None,
    model_type: Optional[str] = "haka",
    include_shap: bool = True,
) -> dict:
    rec = resolve_model_record(db, model_id=model_id, model_type=model_type)
    model, prep_bundle = load_registered_model_and_preprocessor(rec)
    if not prep_bundle:
        raise AppError("Model preprocessing artifact missing", status_code=500)

    df_in = _features_to_dataframe(
        features,
        prep_bundle["raw_feature_cols"],
        prep_bundle["numeric_cols"],
    )
    X_proc = prep_bundle["preprocessor"].transform(df_in).astype(np.float32)
    probs = model.predict_proba(X_proc)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = REVERSE_LABEL_MAPPING[pred_idx]
    prob_dict = {REVERSE_LABEL_MAPPING[i]: round(float(probs[i]), 4) for i in range(3)}

    explanation = {}
    reasoning_report = {}
    if include_shap and prep_bundle.get("background_sample") is not None:
        explanation = compute_local_shap(
            model=model,
            model_type=rec.model_type,
            x_instance=X_proc[0],
            X_background=prep_bundle["background_sample"],
            feature_names=prep_bundle["feature_names"],
            target_class=pred_idx,
        )
        reasoning_report = build_shap_reasoning_report(
            model_name=rec.name,
            model_type=rec.model_type,
            model_version=f"v{rec.version}",
            explainer=explanation.get("explainer", "KernelExplainer"),
            predicted_severity=pred_label,
            probabilities=prob_dict,
            contributions=explanation.get("contributions", []),
            raw_features=features,
            is_global=False,
        )
        explanation["reasoning_report"] = reasoning_report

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
    db.commit()
    db.refresh(pred_row)
    PREDICTIONS_TOTAL.labels(kind="tabular").inc()

    return {
        "prediction_id": pred_row.id,
        "model_id": rec.id,
        "model_name": rec.name,
        "model_type": rec.model_type,
        "predicted_severity": pred_label,
        "probabilities": prob_dict,
        "explanation": explanation,
        "reasoning_report": reasoning_report,
        "created_at": pred_row.created_at,
    }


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
