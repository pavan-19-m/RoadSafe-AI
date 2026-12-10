"""Additional dashboard workflow for visual vehicle damage severity."""

import base64
import hashlib
import io
import threading
import uuid
from zipfile import BadZipFile

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.orm import Session
import torch

from ...core.config import get_settings
from ...core.exceptions import AppError, NotFoundError
from ...db.models import BatchImageExperiment, ImageAnalysis, ModelRecord, TrainingJob, User
from ...db.session import get_db
from ...ml.accident_cnn import accident_eval_transforms, build_accident_resnet18
from ...ml.damage_archive import DAMAGE_CLASSES, MAX_IMAGE, combine_archives, decode_image, inspect_archive
from ...ml.gradcam import run_gradcam_inference
from ...security.rbac import Role, get_current_user, require_roles
from ...services.damage_service import DAMAGE_MODEL, execute_damage_job
from ...services.experiment_settings import current_experiment_settings
from ...services.image_service import analyze_road_image_bytes
from ...storage.factory import get_storage

router = APIRouter(prefix="/images/severity", tags=["Vehicle damage severity"])
_queue_lock = threading.Lock()


@router.get("/models")
def damage_models(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rows = db.query(ModelRecord).filter_by(model_type=DAMAGE_MODEL).order_by(ModelRecord.version.desc()).all()
    return [{"id": row.id, "version": row.version, "status": row.status, "metrics": row.metrics} for row in rows]


@router.post("/upload")
def upload_archive(file: UploadFile | None = File(None), files: list[UploadFile] | None = File(None), db: Session = Depends(get_db),
                   user: User = Depends(require_roles(Role.ADMIN))):
    uploads = [*([file] if file else []), *(files or [])]
    if not uploads:
        raise AppError("Select one or more labelled ZIPs", status_code=400)
    limit = max(1, min(256, get_settings().MAX_DAMAGE_ARCHIVE_MB)) * 1024**2
    remaining = limit
    contents = []
    for upload in uploads:
        content = upload.file.read(remaining + 1)
        if len(content) > remaining:
            raise AppError("Combined ZIP uploads exceed the configured limit", status_code=413)
        contents.append(content)
        remaining -= len(content)
    version, defaults = current_experiment_settings(db)
    try:
        content = combine_archives(contents, limit)
        train, validation, counts = inspect_archive(content, defaults.random_seed, limit)
    except (ValueError, OSError, RuntimeError, BadZipFile) as exc:
        raise AppError(str(exc), status_code=400) from exc
    key = f"datasets/vehicle-damage/{uuid.uuid4().hex}.zip"
    get_storage().put_bytes(key, content, content_type="application/zip")
    sources = [{"filename": upload.filename, "sha256": hashlib.sha256(raw).hexdigest()}
               for upload, raw in zip(uploads, contents)]
    job = TrainingJob(
        model_type=DAMAGE_MODEL, created_by=user.id, status="DRAFT",
        configuration={"archive_key": key, "filename": ", ".join(upload.filename or "archive.zip" for upload in uploads), "sources": sources, "archive_sha256": hashlib.sha256(content).hexdigest(),
                       "train": train, "validation": validation, "counts": counts, "random_seed": defaults.random_seed, "upload_settings_version": version,
                       "origin": "manual", "limitations": "Same-event grouping requires known event provenance."},
        logs=["Archive validated. Waiting for explicit training start."], epoch_history=[],
    )
    db.add(job)
    db.commit()
    return {"job_id": job.id, "counts": counts}


@router.post("/train/{job_id}", status_code=202)
def queue_damage(job_id: str, epochs: int | None = Query(None, ge=1, le=30),
                 batch_size: int = Query(16, ge=1, le=32), learning_rate: float = Query(0.0001, ge=1e-6, le=0.01),
                 patience: int = Query(5, ge=1, le=15), fine_tune: bool = False,
                 db: Session = Depends(get_db), _: User = Depends(require_roles(Role.ADMIN))):
    with _queue_lock:
        job = db.get(TrainingJob, job_id)
        if not job or job.model_type != DAMAGE_MODEL:
            raise AppError("Image dataset job not found", status_code=404)
        if job.status not in {"DRAFT", "FAILED", "CANCELLED"}:
            raise AppError("Image dataset is already queued or trained", status_code=409)
        count = db.query(TrainingJob).filter(TrainingJob.status.in_(["QUEUED", "RUNNING"])).count()
        version, defaults = current_experiment_settings(db)
        if count >= min(get_settings().MAX_CONCURRENT_TRAINING_JOBS, defaults.max_training_jobs):
            raise AppError("Training capacity reached", status_code=429)
        backbone = db.query(ModelRecord).filter_by(model_type="accident_scene_cnn", status="ACTIVE").order_by(
            ModelRecord.version.desc()).first()
        job.configuration = {**job.configuration, "epochs": epochs or defaults.image_epochs, "settings_version": version,
                             "batch_size": batch_size, "learning_rate": learning_rate, "patience": patience, "fine_tune": fine_tune, "backbone": (
            {"id": backbone.id, "version": backbone.version, "artifact_path": backbone.artifact_path}
            if backbone else None
        )}
        job.status, job.progress, job.error_message = "QUEUED", 0, None
        job.epoch_history = []
        job.completed_at = None
        db.commit()
        threading.Thread(target=execute_damage_job, args=(job_id,), daemon=True).start()
    return {"job_id": job_id, "status": "QUEUED"}


@router.post("/predict")
def predict_damage(files: list[UploadFile] = File(...), db: Session = Depends(get_db),
                   user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST))):
    if not 1 <= len(files) <= 10:
        raise AppError("Upload between 1 and 10 images", status_code=400)
    record = db.query(ModelRecord).filter_by(model_type=DAMAGE_MODEL, status="ACTIVE").order_by(
        ModelRecord.version.desc()).first()
    if not record:
        raise AppError("Severity model not trained or no evaluated version is active", status_code=409)
    raw = get_storage().get_bytes(record.artifact_path)
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != DAMAGE_CLASSES or checkpoint["preprocessing"] != "resnet18-imagenet-224-v1":
        raise AppError("Checkpoint metadata is incompatible", status_code=500)
    model = build_accident_resnet18(3, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    items = []
    experiment_id = str(uuid.uuid4())
    storage = get_storage()
    for file in files:
        item = {"filename": file.filename, "model_id": record.id, "model_version": record.version}
        items.append(item)
        content = file.file.read(MAX_IMAGE + 1)
        try:
            if len(content) > MAX_IMAGE:
                raise ValueError("Image exceeds 8 MiB")
            image = decode_image(content)
        except Exception as exc:
            item.update(status="rejected", warning=str(exc))
            continue
        try:
            scene = analyze_road_image_bytes(db, user.id, file.filename or "image.jpg", content,
                                             task_type="accident_scene", run_detector=True)
            item.update(scene=scene.predicted_class, objects=scene.object_detections)
        except NotFoundError:
            item["scene"] = "unavailable"
        except (AppError, OSError, RuntimeError) as exc:
            db.rollback()
            item.update(scene="unavailable", scene_warning=f"Scene analysis failed: {exc}")
        image.thumbnail((768, 768))
        result = run_gradcam_inference(
            model, image, class_names=DAMAGE_CLASSES, target_layer=model.layer4[-1],
            target_layer_name="layer4[-1]", transform=accident_eval_transforms,
        )
        overlay_bytes = result.pop("overlay_png")
        heatmap_bytes = result.pop("heatmap_png")
        original = io.BytesIO()
        image.save(original, format="PNG")
        keys = {kind: f"images/damage/{experiment_id}/{len(items)}_{kind}.png"
                for kind in ("original", "heatmap", "overlay")}
        for kind, data in (("original", original.getvalue()), ("heatmap", heatmap_bytes), ("overlay", overlay_bytes)):
            storage.put_bytes(keys[kind], data, content_type="image/png")
        analysis = ImageAnalysis(
            original_filename=(file.filename or "image.png")[:255], image_path=keys["original"],
            model_id=record.id, predicted_class=result["predicted_class"],
            target_class_explained=result["target_class_explained"], confidence=result["confidence"],
            probabilities=result["probabilities"], gradcam_heatmap_path=keys["heatmap"],
            gradcam_overlay_path=keys["overlay"], target_layer=result["target_layer"],
            task_type="vehicle_damage", object_detections=item.get("objects") or {},
            experiment_id=experiment_id, created_by=user.id,
        )
        db.add(analysis)
        db.flush()
        item["analysis_id"] = analysis.id
        item.update(result, status="estimated" if item["scene"] != "unavailable" else "unverified_scene",
                    overlay_png_base64=base64.b64encode(overlay_bytes).decode(),
                    heatmap_png_base64=base64.b64encode(heatmap_bytes).decode(),
                    original_png_base64=base64.b64encode(original.getvalue()).decode(), warning=(
                        "Accident scene checkpoint is unavailable. This damage estimate is unverified. "
                        if item["scene"] == "unavailable" else
                        "Scene classified Non-Accident. Inspect close-up context and check that the image contains vehicle damage. "
                        if item["scene"] != "Accident" else ""
                    ) + "Scores are uncalibrated. A photograph cannot establish injury outcomes.")
    processed = sum("analysis_id" in item for item in items)
    db.add(BatchImageExperiment(
        id=experiment_id, name="Unseen vehicle damage analysis", dataset_source="Manual image upload",
        model_id=record.id, model_version=record.version, total_selected=len(items),
        total_processed=processed, failed_count=len(items) - processed, metrics={},
        items=[{key: value for key, value in item.items() if not key.endswith("_base64")} for item in items],
        created_by=user.id,
    ))
    db.commit()
    return {"experiment_id": experiment_id, "total": len(items),
            "estimated": sum(item["status"] == "estimated" for item in items), "items": items}
