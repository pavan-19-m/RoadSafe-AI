"""Model registry & evaluation routes (/api/v1/models)."""

import json
import os
from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.exceptions import NotFoundError
from ...db.models import ModelRecord, TrainingJob, User
from ...db.session import get_db
from ...schemas import ModelRecordOut
from ...security.rbac import Role, get_current_user, require_roles
from ...services.audit_service import log_audit_event

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("", response_model=List[ModelRecordOut])
def list_models(
    model_type: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    q = db.query(ModelRecord)
    if model_type:
        q = q.filter(ModelRecord.model_type == model_type)
    if status:
        q = q.filter(ModelRecord.status == status)
    rows = q.order_by(ModelRecord.created_at.desc()).all()
    return [ModelRecordOut.model_validate(r) for r in rows]


@router.get("/ablation")
def get_ablation_results(_: User = Depends(get_current_user)):
    ablation_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "saved_models", "ablation_results.json")
    )
    if not os.path.isfile(ablation_path):
        return {"available": False, "results": {}}
    with open(ablation_path, "r", encoding="utf-8") as f:
        return {"available": True, "results": json.load(f)}


@router.get("/{model_id}", response_model=ModelRecordOut)
def get_model(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not rec:
        raise NotFoundError("Model not found")
    return ModelRecordOut.model_validate(rec)


@router.get("/{model_id}/metrics")
def get_model_metrics(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not rec:
        raise NotFoundError("Model not found")
    return {
        "model_id": rec.id,
        "name": rec.name,
        "model_type": rec.model_type,
        "version": rec.version,
        "metrics": rec.metrics,
    }


@router.get("/{model_id}/history")
def get_model_history(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not rec:
        raise NotFoundError("Model not found")
    versions = (
        db.query(ModelRecord)
        .filter(ModelRecord.name == rec.name)
        .order_by(ModelRecord.version.desc())
        .all()
    )
    job = db.query(TrainingJob).filter(TrainingJob.id == rec.training_job_id).first() if rec.training_job_id else None
    return {
        "model_id": rec.id,
        "versions": [ModelRecordOut.model_validate(v) for v in versions],
        "epoch_history": job.epoch_history if job else [],
    }


@router.patch("/{model_id}/status", response_model=ModelRecordOut)
def set_model_status(
    model_id: str,
    status_value: str = Query(pattern="^(ACTIVE|INACTIVE)$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not rec:
        raise NotFoundError("Model not found")
    rec.status = status_value
    db.commit()
    db.refresh(rec)
    log_audit_event(db, "MODEL_STATUS_CHANGE", "model", user_id=user.id, resource_id=rec.id, details={"status": status_value})
    return ModelRecordOut.model_validate(rec)
