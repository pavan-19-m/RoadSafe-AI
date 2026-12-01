"""Road Hazard CNN training, sample listing, Grad-CAM inference, and 20+ image batch experiment service."""

import io
import os
import uuid
from typing import List, Optional, Tuple
import numpy as np
import torch
from sqlalchemy.orm import Session

from ..core.exceptions import AppError, NotFoundError
from ..core.metrics import PREDICTIONS_TOTAL
from ..db.models import BatchImageExperiment, ImageAnalysis, ModelRecord
from ..ml.evaluator import evaluate_predictions
from ..ml.gradcam import run_gradcam_inference
from ..ml.image_cnn import (
    IMAGE_CLASSES,
    RoadHazardCNN,
    collect_road_images,
    get_image_splits,
    train_road_hazard_cnn,
)
from ..security.upload_security import sanitize_filename, validate_image_upload
from ..storage.factory import get_storage
from .audit_service import log_audit_event

DEFAULT_IMAGE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "images", "train")
)


def train_and_register_cnn(db: Session, user_id: Optional[str] = None, epochs: int = 10) -> ModelRecord:
    if not os.path.isdir(DEFAULT_IMAGE_ROOT):
        raise NotFoundError("Road hazard image directory not found")

    res = train_road_hazard_cnn(DEFAULT_IMAGE_ROOT, epochs=epochs)
    latest = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "road_hazard_cnn")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    next_ver = (latest.version + 1) if latest else 1
    art_key = f"artifacts/models/road_hazard_cnn_v{next_ver}_{uuid.uuid4().hex[:8]}.pt"
    get_storage().put_bytes(art_key, res["artifact_bytes"])

    rec = ModelRecord(
        name="Road Hazard CNN",
        model_type="road_hazard_cnn",
        architecture="4-Layer Conv2d + BatchNorm + GAP (target_layer=conv4)",
        version=next_ver,
        feature_names=IMAGE_CLASSES,
        artifact_path=art_key,
        configuration={"epochs": epochs, "input_size": [224, 224], "classes": IMAGE_CLASSES},
        metrics=res["metrics"],
        random_seed=42,
        training_duration_sec=res["duration_sec"],
        notes="Binary road surface hazard classification (Plain vs Pothole), 70/10/20 split.",
        status="ACTIVE",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def load_active_cnn(db: Session) -> tuple[RoadHazardCNN, ModelRecord]:
    rec = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "road_hazard_cnn", ModelRecord.status == "ACTIVE")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    if not rec:
        raise NotFoundError("No trained Road Hazard CNN model found in registry")
    raw = get_storage().get_bytes(rec.artifact_path)
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    model = RoadHazardCNN(num_classes=len(IMAGE_CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, rec


def list_sample_road_images() -> List[dict]:
    if not os.path.isdir(DEFAULT_IMAGE_ROOT):
        return []
    samples = collect_road_images(DEFAULT_IMAGE_ROOT)
    plain = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 0][:5]
    pothole = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 1][:5]
    return [
        {"sample_id": idx, "filename": os.path.basename(path), "true_label": IMAGE_CLASSES[lbl]}
        for idx, path, lbl in plain + pothole
    ]


def analyze_road_image_bytes(
    db: Session,
    user_id: Optional[str],
    filename: str,
    content: bytes,
    target_class: Optional[int] = None,
    ground_truth_label: Optional[str] = None,
    experiment_id: Optional[str] = None,
    preloaded: Optional[tuple[RoadHazardCNN, ModelRecord]] = None,
) -> ImageAnalysis:
    rgb = validate_image_upload(filename, content)
    model, rec = preloaded if preloaded else load_active_cnn(db)
    gcam = run_gradcam_inference(model, rgb, target_class=target_class, class_names=IMAGE_CLASSES)

    storage = get_storage()
    uid = uuid.uuid4().hex[:12]
    safe_name = sanitize_filename(filename)
    img_key = f"images/uploads/{uid}_{safe_name}"
    hm_key = f"images/gradcam/{uid}_heatmap.png"
    ov_key = f"images/gradcam/{uid}_overlay.png"

    orig_buf = io.BytesIO()
    rgb.save(orig_buf, format="PNG")
    storage.put_bytes(img_key, orig_buf.getvalue(), content_type="image/png")
    storage.put_bytes(hm_key, gcam["heatmap_png"], content_type="image/png")
    storage.put_bytes(ov_key, gcam["overlay_png"], content_type="image/png")

    is_correct = None
    if ground_truth_label is not None:
        is_correct = gcam["predicted_class"].lower() == ground_truth_label.lower()

    row = ImageAnalysis(
        original_filename=os.path.basename(filename)[:200],
        image_path=img_key,
        model_id=rec.id,
        predicted_class=gcam["predicted_class"],
        target_class_explained=gcam["target_class_explained"],
        confidence=gcam["confidence"],
        probabilities=gcam["probabilities"],
        gradcam_heatmap_path=hm_key,
        gradcam_overlay_path=ov_key,
        target_layer=gcam["target_layer"],
        ground_truth_label=ground_truth_label,
        is_correct=is_correct,
        experiment_id=experiment_id,
        created_by=user_id,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    PREDICTIONS_TOTAL.labels(kind="image_cnn").inc()
    return row


def run_batch_image_experiment(
    db: Session,
    user_id: Optional[str],
    name: str,
    uploaded_items: Optional[List[Tuple[str, bytes]]] = None,
    use_heldout_test: bool = False,
) -> BatchImageExperiment:
    model, rec = load_active_cnn(db)
    exp_id = str(uuid.uuid4())

    items_to_run: List[Tuple[str, bytes, Optional[str]]] = []
    if use_heldout_test:
        _, _, test_s = get_image_splits(DEFAULT_IMAGE_ROOT, random_seed=42)
        for path, lbl_idx in test_s:
            with open(path, "rb") as f:
                items_to_run.append((os.path.basename(path), f.read(), IMAGE_CLASSES[lbl_idx]))
        dataset_source = "Held-Out Test Split (data/images/train, 20% stratified split)"
    elif uploaded_items:
        items_to_run = [(fn, data, None) for fn, data in uploaded_items]
        dataset_source = "User Batch Upload"
    else:
        raise AppError("Provide uploaded images or set use_heldout_test=true", status_code=400)

    processed_items = []
    failed_count = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for fn, raw_bytes, gt_label in items_to_run:
        try:
            row = analyze_road_image_bytes(
                db=db,
                user_id=user_id,
                filename=fn,
                content=raw_bytes,
                ground_truth_label=gt_label,
                experiment_id=exp_id,
                preloaded=(model, rec),
            )
            processed_items.append({
                "analysis_id": row.id,
                "filename": row.original_filename,
                "ground_truth": gt_label,
                "predicted_class": row.predicted_class,
                "confidence": row.confidence,
                "is_correct": row.is_correct,
            })
            if gt_label is not None:
                y_true.append(IMAGE_CLASSES.index(gt_label))
                y_pred.append(IMAGE_CLASSES.index(row.predicted_class))
        except Exception:
            failed_count += 1

    metrics: dict = {"has_ground_truth": len(y_true) > 0}
    if y_true:
        metrics.update(evaluate_predictions(np.array(y_true), np.array(y_pred), class_names=IMAGE_CLASSES))

    exp = BatchImageExperiment(
        id=exp_id,
        name=name,
        dataset_source=dataset_source,
        model_id=rec.id,
        model_version=rec.version,
        total_selected=len(items_to_run),
        total_processed=len(processed_items),
        failed_count=failed_count,
        metrics=metrics,
        items=processed_items,
        created_by=user_id,
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    log_audit_event(
        db,
        "IMAGE_BATCH_EXPERIMENT",
        "batch_image_experiment",
        user_id=user_id,
        resource_id=exp.id,
        details={"total_processed": exp.total_processed},
    )
    return exp
