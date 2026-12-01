"""Training job routes (/api/v1/training)."""

from typing import List
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import NotFoundError
from ...db.models import TrainingJob, User
from ...db.session import get_db
from ...schemas import TrainingJobOut, TrainingStartRequest
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.training_service import cancel_training_job, create_and_dispatch_training_job

router = APIRouter(prefix="/training", tags=["Training"])


@router.post("", response_model=TrainingJobOut, status_code=202)
def start_training(
    payload: TrainingStartRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("train", get_settings().RATE_LIMIT_TRAIN_PER_MIN)),
):
    cfg = payload.model_dump(exclude={"dataset_id", "model_types"})
    job = create_and_dispatch_training_job(
        db=db,
        user_id=user.id,
        dataset_id=payload.dataset_id,
        model_types=payload.model_types,
        config=cfg,
    )
    return TrainingJobOut.model_validate(job)


@router.get("", response_model=List[TrainingJobOut])
def list_training_jobs(
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    jobs = db.query(TrainingJob).order_by(TrainingJob.created_at.desc()).offset(offset).limit(limit).all()
    return [TrainingJobOut.model_validate(j) for j in jobs]


@router.get("/{job_id}", response_model=TrainingJobOut)
def get_training_job(job_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise NotFoundError("Training job not found")
    return TrainingJobOut.model_validate(job)


@router.get("/{job_id}/logs")
def get_training_logs(job_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise NotFoundError("Training job not found")
    return {
        "job_id": job.id,
        "status": job.status,
        "progress": job.progress,
        "logs": job.logs,
        "epoch_history": job.epoch_history,
        "error_message": job.error_message,
    }


@router.post("/{job_id}/cancel", response_model=TrainingJobOut)
def cancel_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    return TrainingJobOut.model_validate(cancel_training_job(db, job_id, user.id))
