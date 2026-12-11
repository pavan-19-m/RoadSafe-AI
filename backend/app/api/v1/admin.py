"""Dashboard summary, admin audit logs, and system status routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...db.models import AuditLog, Dataset, ImageAnalysis, ModelRecord, Prediction, TrainingJob, User
from ...db.session import get_db
from ...security.rbac import Role, get_current_user, require_roles

from ...services.dataset_service import dataset_source_kind

router = APIRouter(tags=["Dashboard & Admin"])


@router.get("/dashboard/summary")
def dashboard_summary(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    datasets = db.query(Dataset).filter(Dataset.status != "ARCHIVED").order_by(Dataset.created_at.desc()).all()
    total_records = sum(d.row_count for d in datasets)
    latest_dataset = datasets[0] if datasets else None
    severity_dist = latest_dataset.quality_summary.get("class_distribution", {}) if latest_dataset else {}

    tabular_models = (
        db.query(ModelRecord)
        .filter(
            ModelRecord.status == "ACTIVE",
            ModelRecord.model_type.in_(["logistic_regression", "gradient_boosting", "standalone_kan", "haka"]),
        )
        .order_by(ModelRecord.created_at.desc())
        .all()
    )
    active_haka = [model for model in tabular_models if model.model_type == "haka"]
    best_model = max(active_haka, key=lambda model: model.version, default=None)

    latest_job = db.query(TrainingJob).order_by(TrainingJob.created_at.desc()).first()
    recent_preds = db.query(Prediction).order_by(Prediction.created_at.desc()).limit(5).all()
    img_count = db.query(ImageAnalysis).count()

    return {
        "total_datasets": len(datasets),
        "total_accident_records": total_records,
        "trained_models_count": db.query(ModelRecord).filter(ModelRecord.status == "ACTIVE").count(),
        "image_analyses_count": img_count,
        "best_verified_model": {
            "id": best_model.id,
            "name": best_model.name,
            "model_type": best_model.model_type,
            "version": best_model.version,
            "macro_f1": (best_model.metrics or {}).get("macro_f1"),
            "accuracy": (best_model.metrics or {}).get("accuracy"),
        }
        if best_model
        else None,
        "latest_training_job": {
            "id": latest_job.id,
            "model_type": latest_job.model_type,
            "status": latest_job.status,
            "progress": latest_job.progress,
            "created_at": latest_job.created_at,
        }
        if latest_job
        else None,
        "severity_distribution": severity_dist,
        "latest_dataset": {
            "id": latest_dataset.id,
            "name": latest_dataset.name,
            "row_count": latest_dataset.row_count,
            "is_synthetic": dataset_source_kind(latest_dataset) == "synthetic",
        }
        if latest_dataset
        else None,
        "recent_predictions": [
            {
                "id": p.id,
                "model_name": p.model_name,
                "predicted_class": p.predicted_class,
                "created_at": p.created_at,
            }
            for p in recent_preds
        ],
    }


@router.get("/admin/audit-logs")
def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(Role.ADMIN)),
):
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).offset(offset).limit(limit).all()
    return [
        {
            "id": r.id,
            "user_id": r.user_id,
            "action": r.action,
            "resource_type": r.resource_type,
            "resource_id": r.resource_id,
            "details": r.details,
            "ip_address": r.ip_address,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/admin/system")
def get_system_info(_: User = Depends(require_roles(Role.ADMIN))):
    s = get_settings()
    return {
        "app_name": s.APP_NAME,
        "environment": s.APP_ENV,
        "storage_backend": s.STORAGE_BACKEND,
        "use_celery_broker": s.USE_CELERY_BROKER,
        "max_upload_size_mb": s.MAX_UPLOAD_SIZE_MB,
        "max_concurrent_training_jobs": s.MAX_CONCURRENT_TRAINING_JOBS,
        "allow_registration": s.ALLOW_REGISTRATION,
    }
