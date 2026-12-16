"""Multi-task Vision, Object Detection, Grad-CAM & Batch Experiment routes (/api/v1/images)."""

import io
import os
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import AppError, NotFoundError
from ...db.models import BatchImageExperiment, ImageAnalysis, ModelRecord, User
from ...db.session import get_db
from ...ml.accident_cnn import ACCIDENT_CLASSES, collect_accident_images
from ...ml.damage_archive import DAMAGE_CLASSES, MAX_IMAGE
from ...services.damage_service import DAMAGE_MODEL
from ...ml.image_cnn import IMAGE_CLASSES, collect_road_images
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.image_service import (
    DEFAULT_ACCIDENT_ROOT,
    DEFAULT_IMAGE_ROOT,
    analyze_road_image_bytes,
    list_sample_road_images,
    run_batch_image_experiment,
    train_and_register_accident_cnn,
    train_and_register_cnn,
)
from ...services.structured_report_service import build_structured_image_report
from ...storage.factory import get_storage

router = APIRouter(prefix="/images", tags=["Image Analysis & Grad-CAM"])


@router.get("/models-info")
def get_vision_models_info(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    acc_rec = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "accident_scene_cnn", ModelRecord.status == "ACTIVE")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    road_rec = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "road_hazard_cnn", ModelRecord.status == "ACTIVE")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    damage_rec = (db.query(ModelRecord).filter_by(model_type=DAMAGE_MODEL, status="ACTIVE")
                  .order_by(ModelRecord.version.desc()).first())
    return {
        "tasks": [
            {
                "task_type": "accident_scene",
                "name": acc_rec.name if acc_rec else "Accident Scene CNN (ResNet18)",
                "purpose": "Binary classification of traffic scenes (Accident vs Non_Accident) with Grad-CAM on layer4[-1].",
                "dataset_source": "HuggingFace: hiennguyen9874/traffic-accident-detection (120 balanced samples)",
                "labels": ACCIDENT_CLASSES,
                "version": acc_rec.version if acc_rec else None,
                "metrics": acc_rec.metrics if acc_rec else None,
                "limitations": "Does not localize part-level vehicle damage, helmets, seatbelts, or crash causation.",
            },
            {
                "task_type": "road_surface",
                "name": road_rec.name if road_rec else "Road Hazard CNN",
                "purpose": "Binary classification of road surface distress (Plain vs Pothole) with Grad-CAM on conv4.",
                "dataset_source": "data/images/train/ (112 road surface images: 60 Plain, 52 Pothole)",
                "labels": IMAGE_CLASSES,
                "version": road_rec.version if road_rec else None,
                "metrics": road_rec.metrics if road_rec else None,
                "limitations": "Road-surface classification only; never used for accident severity or crash causation.",
            },
            {
                "task_type": "vehicle_damage",
                "name": damage_rec.name if damage_rec else "Vehicle Damage Severity (ResNet18)",
                "purpose": "Classifies visible vehicle damage.",
                "labels": DAMAGE_CLASSES,
                "version": damage_rec.version if damage_rec else None,
                "metrics": damage_rec.metrics if damage_rec else None,
                "limitations": "Visible damage cannot establish human injury severity.",
            },
            {
                "task_type": "object_detection",
                "name": "FasterRCNN-ResNet50-FPN-v2",
                "purpose": "Pretrained object detection for vehicles (car, motorcycle, bus, truck, bicycle), people, and traffic control.",
                "dataset_source": "COCO 2017 (TorchVision DEFAULT weights)",
                "labels": ["person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign"],
                "limitations": "Detects object classes only; does not detect vehicle damage, helmets, or seatbelts.",
            },
            {
                "task_type": "helmet_seatbelt_damage",
                "name": "Helmet, Seatbelt & Part-Damage Segmentation",
                "purpose": "Not implemented",
                "status": "UNSUPPORTED",
                "limitations": "No validated helmet/seatbelt or part-damage labeled dataset/model is currently integrated.",
            },
        ]
    }


@router.get("/samples")
def get_sample_images(
    task_type: str = Query(default="accident_scene", pattern="^(accident_scene|road_surface)$"),
    _: User = Depends(get_current_user),
):
    return {"task_type": task_type, "samples": list_sample_road_images(task_type=task_type)}


@router.post("/train-cnn")
def train_cnn(
    task_type: str = Query(default="accident_scene", pattern="^(accident_scene|road_surface)$"),
    epochs: int = Query(default=8, ge=2, le=40),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    if task_type == "road_surface":
        rec = train_and_register_cnn(db, user_id=user.id, epochs=epochs)
    else:
        rec = train_and_register_accident_cnn(db, user_id=user.id, epochs=epochs)
    return {"model_id": rec.id, "name": rec.name, "version": rec.version, "metrics": rec.metrics}


@router.post("/analyze")
async def analyze_image(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[int] = Query(default=None),
    task_type: str = Query(default="accident_scene", pattern="^(accident_scene|road_surface|vehicle_damage)$"),
    target_class: Optional[int] = Query(default=None, ge=0, le=2),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("image", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    if target_class == 2 and task_type != "vehicle_damage":
        raise AppError("Grad-CAM target is outside this model’s class range", status_code=422)
    gt_label = None
    if file is not None:
        limit = MAX_IMAGE if task_type == "vehicle_damage" else get_settings().MAX_IMAGE_SIZE_MB * 1024**2
        content = await file.read(limit + 1)
        filename = file.filename or "road_image.jpg"
    elif sample_id is not None:
        if task_type == "vehicle_damage":
            raise AppError("Upload a vehicle photo for damage analysis", status_code=422)
        if task_type == "road_surface":
            samples = collect_road_images(DEFAULT_IMAGE_ROOT)
            classes = IMAGE_CLASSES
        else:
            samples = collect_accident_images(DEFAULT_ACCIDENT_ROOT)
            classes = ACCIDENT_CLASSES
        if sample_id < 0 or sample_id >= len(samples):
            raise NotFoundError("Sample image not found")
        path, lbl_idx = samples[sample_id]
        gt_label = classes[lbl_idx]
        filename = os.path.basename(path)
        with open(path, "rb") as f:
            content = f.read()
    else:
        raise NotFoundError("Provide either an uploaded image file or a valid sample_id")

    row = analyze_road_image_bytes(
        db,
        user.id,
        filename,
        content,
        task_type=task_type,
        target_class=target_class,
        ground_truth_label=gt_label,
        run_detector=task_type != "vehicle_damage",
    )
    model_rec = db.query(ModelRecord).filter(ModelRecord.id == row.model_id).first() if row.model_id else None
    return {
        "id": row.id,
        "original_filename": row.original_filename,
        "task_type": row.task_type,
        "model_id": row.model_id,
        "model_version": model_rec.version if model_rec else None,
        "model_name": model_rec.name if model_rec else None,
        "predicted_class": row.predicted_class,
        "target_class_explained": row.target_class_explained,
        "confidence": row.confidence,
        "probabilities": row.probabilities,
        "target_layer": row.target_layer,
        "object_detections": row.object_detections,
        "ground_truth_label": row.ground_truth_label,
        "is_correct": row.is_correct,
        "structured_report": None if row.task_type == "vehicle_damage" else build_structured_image_report(
            row, model_rec, object_detection=row.object_detections, task_type=row.task_type
        ),
        "created_at": row.created_at,
    }


@router.post("/batch-analyze")
async def batch_analyze_images(
    files: Optional[List[UploadFile]] = File(default=None),
    use_heldout_test: bool = Query(default=False),
    task_type: str = Query(default="accident_scene", pattern="^(accident_scene|road_surface)$"),
    name: str = Query(default="24-Image Held-Out Accident Scene Experiment"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("image", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    uploaded_items = None
    if files:
        uploaded_items = [(f.filename or "image.jpg", await f.read()) for f in files]
    exp = run_batch_image_experiment(
        db=db,
        user_id=user.id,
        name=name,
        task_type=task_type,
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
    ids = {row.model_id for row in rows if row.model_id}
    models = {model.id: (model.name, model.version) for model in db.query(ModelRecord).filter(ModelRecord.id.in_(ids)).all()}
    return [
        {
            "id": r.id,
            "original_filename": r.original_filename,
            "task_type": r.task_type,
            "model_version": models.get(r.model_id, (None, None))[1],
            "model_name": models.get(r.model_id, (None, None))[0],
            "predicted_class": r.predicted_class,
            "target_class_explained": r.target_class_explained,
            "confidence": r.confidence,
            "probabilities": r.probabilities,
            "target_layer": r.target_layer,
            "object_detections": r.object_detections,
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
        "task_type": r.task_type,
        "model_id": r.model_id,
        "model_version": model_rec.version if model_rec else None,
        "model_name": model_rec.name if model_rec else None,
        "predicted_class": r.predicted_class,
        "target_class_explained": r.target_class_explained,
        "confidence": r.confidence,
        "probabilities": r.probabilities,
        "target_layer": r.target_layer,
        "object_detections": r.object_detections,
        "ground_truth_label": r.ground_truth_label,
        "is_correct": r.is_correct,
        "structured_report": build_structured_image_report(
            r, model_rec, object_detection=r.object_detections, task_type=r.task_type
        ),
        "created_at": r.created_at,
    }


@router.get("/analyses/{analysis_id}/report")
def get_analysis_report(analysis_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis_id).first()
    if not r:
        raise NotFoundError("Image analysis not found")
    model_rec = db.query(ModelRecord).filter(ModelRecord.id == r.model_id).first() if r.model_id else None
    return build_structured_image_report(
        r, model_rec, object_detection=r.object_detections, task_type=r.task_type
    )


@router.get("/analyses/{analysis_id}/gradcam")
def get_gradcam_artifact(
    analysis_id: str,
    kind: str = Query(default="overlay", pattern="^(original|heatmap|overlay|annotated)$"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    r = db.query(ImageAnalysis).filter(ImageAnalysis.id == analysis_id).first()
    if not r:
        raise NotFoundError("Image analysis not found")
    if kind == "original":
        key = r.image_path
    elif kind == "heatmap":
        key = r.gradcam_heatmap_path
    elif kind == "annotated":
        key = r.annotated_image_path or r.image_path
    else:
        key = r.gradcam_overlay_path
    data = get_storage().get_bytes(key)
    return StreamingResponse(io.BytesIO(data), media_type="image/png")
