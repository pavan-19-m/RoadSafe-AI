"""SHAP explainability routes (/api/v1/explanations)."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import NotFoundError
from ...db.models import Prediction, User
from ...db.session import get_db
from ...schemas import ShapRequest
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.model_service import explain_global_for_model, predict_single

router = APIRouter(prefix="/explanations", tags=["Explainability"])


@router.post("/shap")
def run_shap_explanation(
    payload: ShapRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("shap", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    if payload.features:
        return predict_single(
            db=db,
            user_id=user.id,
            features=payload.features,
            model_id=payload.model_id,
            model_type=payload.model_type,
            include_shap=True,
            target_class=payload.target_class,
        )
    return explain_global_for_model(db, model_id=payload.model_id, model_type=payload.model_type)


@router.get("/{prediction_id}")
def get_explanation(prediction_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not r:
        raise NotFoundError("Explanation not found")
    return {
        "prediction_id": r.id,
        "model_name": r.model_name,
        "predicted_class": r.predicted_class,
        "probabilities": r.probabilities,
        "explanation": r.explanation_data,
        "reasoning_report": (r.explanation_data or {}).get("reasoning_report", {}),
        "created_at": r.created_at,
    }
