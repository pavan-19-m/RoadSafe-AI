"""Severity prediction routes (/api/v1/predictions)."""

import io
from typing import List
import pandas as pd
from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import AppError, NotFoundError
from ...db.models import Prediction, User
from ...db.session import get_db
from ...schemas import PredictionRequest
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.model_service import predict_single

router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("")
def create_prediction(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("predict", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    return predict_single(
        db=db,
        user_id=user.id,
        features=payload.features,
        model_id=payload.model_id,
        model_type=payload.model_type,
        include_shap=payload.include_shap,
    )


@router.post("/batch")
async def batch_predict(
    file: UploadFile = File(...),
    model_type: str = Query(default="haka"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("predict", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    import numpy as np
    from ...ml.preprocessing import CLASS_NAMES, parse_hour_column
    from ...services.model_service import load_registered_model_and_preprocessor, resolve_model_record

    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise AppError("Invalid CSV file for batch prediction", status_code=400)

    if len(df) == 0:
        raise AppError("Uploaded CSV has zero rows", status_code=400)
    max_rows = get_settings().MAX_BATCH_PREDICTION_ROWS
    if len(df) > max_rows:
        raise AppError(f"Batch prediction limited to {max_rows} rows", status_code=413)

    rec = resolve_model_record(db, model_id=None, model_type=model_type)
    model, prep_bundle = load_registered_model_and_preprocessor(rec)
    if not prep_bundle:
        raise AppError("Preprocessing pipeline missing for selected model", status_code=500)

    df_norm = df.copy()
    df_norm.columns = [str(c).strip().lower() for c in df_norm.columns]
    df_norm = parse_hour_column(df_norm)
    for col in prep_bundle["raw_feature_cols"]:
        if col not in df_norm.columns:
            df_norm[col] = np.nan

    X_vec = prep_bundle["preprocessor"].transform(df_norm[prep_bundle["raw_feature_cols"]]).astype(np.float32)
    probs_all = model.predict_proba(X_vec)

    results = []
    for idx, probs in enumerate(probs_all):
        pred_idx = int(np.argmax(probs))
        pred_label = CLASS_NAMES[pred_idx]
        prob_dict = {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)}
        results.append({
            "row_index": idx,
            "predicted_severity": pred_label,
            "confidence": round(float(probs[pred_idx]), 4),
            "probabilities": prob_dict,
        })

    return {
        "count": len(results),
        "model_id": rec.id,
        "model_name": rec.name,
        "model_version": rec.version,
        "model_type": rec.model_type,
        "predictions": results,
    }


@router.get("")
def list_predictions(
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(Prediction).order_by(Prediction.created_at.desc()).offset(offset).limit(limit).all()
    return [
        {
            "id": r.id,
            "model_id": r.model_id,
            "model_name": r.model_name,
            "predicted_class": r.predicted_class,
            "probabilities": r.probabilities,
            "input_data": r.input_data,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/{prediction_id}")
def get_prediction(prediction_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not r:
        raise NotFoundError("Prediction not found")
    return {
        "id": r.id,
        "model_id": r.model_id,
        "model_name": r.model_name,
        "predicted_class": r.predicted_class,
        "probabilities": r.probabilities,
        "input_data": r.input_data,
        "explanation_data": r.explanation_data,
        "created_at": r.created_at,
    }
