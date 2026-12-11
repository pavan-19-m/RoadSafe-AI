"""Model registry & evaluation routes (/api/v1/models)."""

import json
import os
import io

import torch
from typing import List, Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.exceptions import AppError, NotFoundError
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


def check_artifacts(record):
    from ...ml.accident_cnn import build_accident_resnet18
    from ...ml.image_cnn import RoadHazardCNN
    from ....models.image_cnn import RoadHazardCNN as LegacyRoadHazardCNN
    from ...services.damage_service import DAMAGE_MODEL
    from ...services.model_service import feature_schema, load_registered_model_and_preprocessor
    from ...storage.factory import get_storage

    if record.model_type in {"road_hazard_cnn", "accident_scene_cnn", DAMAGE_MODEL}:
        raw = get_storage().get_bytes(record.artifact_path)
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if record.model_type == "road_hazard_cnn":
            legacy = "model_state_dict" in checkpoint
            model = LegacyRoadHazardCNN() if legacy else RoadHazardCNN()
            state = checkpoint["model_state_dict" if legacy else "state_dict"]
        else:
            damage = record.model_type == DAMAGE_MODEL
            if damage and (checkpoint["class_names"] != ["Minor", "Moderate", "Severe"]
                           or checkpoint["preprocessing"] != "resnet18-imagenet-224-v1"):
                raise ValueError("Damage checkpoint metadata is incompatible")
            model = build_accident_resnet18(3 if damage else 2, pretrained=False)
            state = checkpoint["state_dict"]
        model.load_state_dict(state)
        return {"labels": checkpoint.get("class_names")}
    model, bundle = load_registered_model_and_preprocessor(record)
    if not bundle or bundle.get("background_sample") is None:
        raise ValueError("Fitted preprocessing or SHAP background is missing")
    if model.predict_proba(bundle["background_sample"][:1]).shape != (1, 3):
        raise ValueError("Checkpoint output is incompatible with the fitted preprocessing")
    return {"schema": feature_schema(bundle), "preprocessing_sha256": bundle["preprocessing_sha256"]}


@router.get("/{model_id}/verify")
def verify_model(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    record = db.get(ModelRecord, model_id)
    if not record:
        raise NotFoundError("Model not found")
    try:
        details = check_artifacts(record)
    except Exception as exc:
        return {"compatible": False, "detail": str(exc)}
    return {"compatible": True, "detail": "Checkpoint loaded successfully", **details}


@router.patch("/{model_id}/status", response_model=ModelRecordOut)
def set_model_status(
    model_id: str,
    status_value: str = Query(pattern="^(ACTIVE|INACTIVE)$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN)),
):
    rec = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not rec:
        raise NotFoundError("Model not found")
    if status_value == "ACTIVE":
        try:
            check_artifacts(rec)
        except Exception as exc:
            raise AppError(f"Cannot activate this version: {exc}", status_code=409) from exc
        db.query(ModelRecord).filter(
            ModelRecord.model_type == rec.model_type, ModelRecord.id != rec.id, ModelRecord.status == "ACTIVE"
        ).update({"status": "INACTIVE"}, synchronize_session=False)
    rec.status = status_value
    db.commit()
    db.refresh(rec)
    log_audit_event(db, "MODEL_STATUS_CHANGE", "model", user_id=user.id, resource_id=rec.id, details={"status": status_value})
    return ModelRecordOut.model_validate(rec)
