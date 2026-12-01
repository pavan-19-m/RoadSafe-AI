"""Road hazard image classification, structured report, Grad-CAM & 20+ image batch experiment routes."""

import io
import os
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import NotFoundError
from ...db.models import BatchImageExperiment, ImageAnalysis, ModelRecord, User
from ...db.session import get_db
from ...ml.image_cnn import collect_road_images
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.image_service import (
    DEFAULT_IMAGE_ROOT,
    analyze_road_image_bytes,
    list_sample_road_images,
    run_batch_image_experiment,
    train_and_register_cnn,
)
from ...services.structured_report_service import build_structured_image_report
from ...storage.factory import get_storage

router = APIRouter(prefix="/images", tags=["Image Analysis & Grad-CAM"])


@router.get("/samples")
def get_sample_images(_: User = Depends(get_current_user)):
    return {"samples": list_sample_road_images()}


@router.get("/samples/{sample_id}/file")
def get_sample_image_file(sample_id: int, _: User = Depends(get_current_user)):
    samples = collect_road_images(DEFAULT_IMAGE_ROOT)
    if sample_id < 0 or sample_id >= len(samples):
        raise NotFoundError("Sample image not found")
    path, _ = samples[sample_id]
    with open(path, "rb") as f:
        data = f.read()
    return StreamingResponse(io.BytesIO(data), media_type="image/jpeg")


@router.post("/train-cnn")
def train_cnn(
    epochs: int = Query(default=10, ge=2, le=40),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    rec = train_and_register_cnn(db, user_id=user.id, epochs=epochs)
    return {"model_id": rec.id, "name": rec.name, "version": rec.version, "metrics": rec.metrics}


@router.post("/analyze")
async def analyze_image(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[int] = Query(default=None),
    target_class: Optional[int] = Query(default=None, ge=0, le=1),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("image", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    gt_label = None
    if file is not None:
        content = await file.read()
        filename = file.filename or "road_image.jpg"
    elif sample_id is not None:
        samples = collect_road_images(DEFAULT_IMAGE_ROOT)
        if sample_id < 0 or sample_id >= len(samples):
            raise NotFoundError("Sample image not found")
        path, lbl_idx = samples[sample_id]
        gt_label = ["Plain", "Pothole"][lbl_idx]
        filename = os.path.basename(path)
        with open(path, "rb") as f:
            content = f.read()
    else:
        raise NotFoundError("Provide either an uploaded image file or a valid sample_id")

    row = analyze_road_image_bytes(
        db, user.id, filename, content, target_class=target_class, ground_truth_label=gt_label
    )
    model_rec = db.query(ModelRecord).filter(ModelRecord.id == row.model_id).first() if row.model_id else None
    return {
        "id": row.id,
        "original_filename": row.original_filename,
        "predicted_class": row.predicted_class,
        "target_class_explained": row.target_class_explained,
        "confidence": row.confidence,
        "probabilities": row.probabilities,
        "target_layer": row.target_layer,
        "ground_truth_label": row.ground_truth_label,
        "is_correct": row.is_correct,
        "structured_report": build_structured_image_report(row, model_rec),
        "created_at": row.created_at,
    }


@router.post("/batch-analyze")
async def batch_analyze_images(
    files: Optional[List[UploadFile]] = File(default=None),
    use_heldout_test: bool = Query(default=False),
    name: str = Query(default="23-Image Held-Out Road Hazard Experiment"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("image", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    uploaded_items = None
    if files:
        uploaded_items = []
        for f in files:
            uploaded_items.append((f.filename or "image.jpg", await f.read()))
    exp = run_batch_image_experiment(
        db=db,
        user_id=user.id,
        name=name,
        uploaded_items=uploaded_items,
        use_heldout_test=use_heldout_test,
    )
    return {
        "id": exp.id,
        "name": exp.name,
        "dataset_source": exp.dataset_source,
        "model_version": exp.model_version,
        "total_selected": exp.total_selected,
        "total_processed": exp.total_processed,
        "failed_count": exp.failed_count,
        "metrics": exp.metrics,
        "items": exp.items,
        "created_at": exp.created_at,
    }


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rows = db.query(BatchImageExperiment).order_by(BatchImageExperiment.created_at.desc()).limit(25).all()
    return [
        {
            "id": e.id,
            "name": e.name,
            "dataset_source": e.dataset_source,
            "model_version": e.model_version,
            "total_selected": e.total_selected,
            "total_processed": e.total_processed,
            "failed_count": e.failed_count,
            "metrics": e.metrics,
            "items": e.items,
            "created_at": e.created_at,
        }
        for e in rows
    ]


@router.get("/analyses")
def list_analyses(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(ImageAnalysis).order_by(ImageAnalysis.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "original_filename": r.original_filename,
            "predicted_class": r.predicted_class,
            "target_class_explained": r.target_class_explained,
            "confidence": r.confidence,
            "probabilities": r.probabilities,
            "target_layer": r.target_layer,
            "ground_truth_label": r.ground_truth_label,
            "is_correct": r.is_correct,
            "experiment_id": r.experiment_id,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis_id).first()
    if not r:
        raise NotFoundError("Image analysis not found")
    model_rec = db.query(ModelRecord).filter(ModelRecord.id == r.model_id).first() if r.model_id else None
    return {
        "id": r.id,
        "original_filename": r.original_filename,
        "predicted_class": r.predicted_class,
        "target_class_explained": r.target_class_explained,
        "confidence": r.confidence,
        "probabilities": r.probabilities,
        "target_layer": r.target_layer,
        "ground_truth_label": r.ground_truth_label,
        "is_correct": r.is_correct,
        "structured_report": build_structured_image_report(r, model_rec),
        "created_at": r.created_at,
    }


@router.get("/analyses/{analysis_id}/report")
def get_analysis_report(analysis_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis_id).first()
    if not r:
        raise NotFoundError("Image analysis not found")
    model_rec = db.query(ModelRecord).filter(ModelRecord.id == r.model_id).first() if r.model_id else None
    return build_structured_image_report(r, model_rec)


@router.get("/analyses/{analysis_id}/gradcam")
def get_gradcam_artifact(
    analysis_id: str,
    kind: str = Query(default="overlay", pattern="^(original|heatmap|overlay)$"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    r = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis_id).first()
    if not r:
        raise NotFoundError("Image analysis not found")
    key = r.image_path if kind == "original" else (r.gradcam_heatmap_path if kind == "heatmap" else r.gradcam_overlay_path)
    data = get_storage().get_bytes(key)
    return StreamingResponse(io.BytesIO(data), media_type="image/png")
