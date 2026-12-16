"""Multi-task Vision Service: AccidentSceneCNN (ResNet18), RoadHazardCNN (Plain/Pothole), COCO FasterRCNN, & Grad-CAM."""

import logging
import hashlib
import io
from pathlib import Path
import os
import uuid
from typing import List, Optional, Tuple
import numpy as np
import torch
from sqlalchemy.orm import Session

from ..core.exceptions import AppError, NotFoundError
from ..core.metrics import PREDICTIONS_TOTAL
from ..db.models import BatchImageExperiment, ImageAnalysis, ModelRecord
from ..ml.accident_cnn import (
    ACCIDENT_CLASSES,
    accident_eval_transforms,
    build_accident_resnet18,
    collect_accident_images,
    get_accident_image_splits,
    train_accident_scene_cnn,
)
from ..ml.evaluator import evaluate_predictions
from ..ml.gradcam import run_gradcam_inference
from ..ml.image_cnn import (
    IMAGE_CLASSES,
    RoadHazardCNN,
    collect_road_images,
    get_image_splits,
    train_road_hazard_cnn,
)
from ..ml.object_detector import detect_road_objects
from ...models.image_cnn import RoadHazardCNN as LegacyRoadHazardCNN
from ..security.upload_security import sanitize_filename, validate_image_upload
from ..storage.factory import get_storage
from .damage_service import load_active_damage_model
from ..ml.damage_archive import DAMAGE_CLASSES, MAX_IMAGE, decode_image
from .audit_service import log_audit_event

DEFAULT_IMAGE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "images", "train")
)
DEFAULT_ACCIDENT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "accident_scene_images")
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


def train_and_register_accident_cnn(db: Session, user_id: Optional[str] = None, epochs: int = 8) -> ModelRecord:
    if not os.path.isdir(DEFAULT_ACCIDENT_ROOT):
        raise NotFoundError("Accident scene image directory not found")

    res = train_accident_scene_cnn(DEFAULT_ACCIDENT_ROOT, epochs=epochs)
    latest = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "accident_scene_cnn")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    next_ver = (latest.version + 1) if latest else 1
    art_key = f"artifacts/models/accident_scene_cnn_v{next_ver}_{uuid.uuid4().hex[:8]}.pt"
    get_storage().put_bytes(art_key, res["artifact_bytes"])

    rec = ModelRecord(
        name="Accident Scene CNN (ResNet18)",
        model_type="accident_scene_cnn",
        architecture="ResNet18 Transfer Learning (target_layer=layer4[-1])",
        version=next_ver,
        feature_names=ACCIDENT_CLASSES,
        artifact_path=art_key,
        configuration={"epochs": epochs, "input_size": [224, 224], "classes": ACCIDENT_CLASSES},
        metrics=res["metrics"],
        random_seed=42,
        training_duration_sec=res["duration_sec"],
        notes="Traffic Accident vs Non_Accident scene classification (hiennguyen9874/traffic-accident-detection), 70/10/20 split.",
        status="ACTIVE",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def register_bundled_road_model(db: Session):
    """Register the verified local legacy artifact without fitting or rewriting it."""
    if db.query(ModelRecord).filter_by(model_type="road_hazard_cnn").first():
        return
    path = Path(__file__).resolve().parents[3] / "saved_models" / "road_hazard_cnn.pt"
    if not path.is_file():
        return
    raw = path.read_bytes()
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != IMAGE_CLASSES:
        raise ValueError("Bundled road checkpoint labels differ")
    LegacyRoadHazardCNN().load_state_dict(checkpoint["model_state_dict"])
    digest = hashlib.sha256(raw).hexdigest()
    key = f"artifacts/models/road_legacy_{digest}.pt"
    get_storage().put_bytes(key, raw)
    db.add(ModelRecord(
        name="Road Hazard CNN (Bundled Legacy)", model_type="road_hazard_cnn",
        architecture="Legacy four-layer RoadHazardCNN", version=1, artifact_path=key,
        configuration={"origin": "bundled legacy", "artifact_sha256": digest},
        metrics={"legacy_validation_accuracy": checkpoint.get("final_val_acc")},
        status="ACTIVE",
    ))
    db.commit()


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
    if "model_state_dict" in ckpt:
        model = LegacyRoadHazardCNN(num_classes=len(IMAGE_CLASSES))
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = RoadHazardCNN(num_classes=len(IMAGE_CLASSES))
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, rec


def load_active_accident_cnn(db: Session) -> tuple[torch.nn.Module, ModelRecord]:
    rec = (
        db.query(ModelRecord)
        .filter(ModelRecord.model_type == "accident_scene_cnn", ModelRecord.status == "ACTIVE")
        .order_by(ModelRecord.version.desc())
        .first()
    )
    if not rec:
        raise NotFoundError("No trained Accident Scene CNN model found in registry")
    raw = get_storage().get_bytes(rec.artifact_path)
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if ckpt.get("class_names", ACCIDENT_CLASSES) != ACCIDENT_CLASSES:
        raise AppError("Accident Scene checkpoint class order differs from the configured labels", status_code=409)
    model = build_accident_resnet18(num_classes=len(ACCIDENT_CLASSES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, rec


def list_sample_road_images(task_type: str = "accident_scene") -> List[dict]:
    if task_type == "road_surface":
        if not os.path.isdir(DEFAULT_IMAGE_ROOT):
            return []
        samples = collect_road_images(DEFAULT_IMAGE_ROOT)
        c0 = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 0][:5]
        c1 = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 1][:5]
        return [
            {"sample_id": idx, "filename": os.path.basename(path), "true_label": IMAGE_CLASSES[lbl]}
            for idx, path, lbl in c0 + c1
        ]
    if not os.path.isdir(DEFAULT_ACCIDENT_ROOT):
        return []
    samples = collect_accident_images(DEFAULT_ACCIDENT_ROOT)
    c0 = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 0][:5]
    c1 = [(i, p, lbl) for i, (p, lbl) in enumerate(samples) if lbl == 1][:5]
    return [
        {"sample_id": idx, "filename": os.path.basename(path), "true_label": ACCIDENT_CLASSES[lbl]}
        for idx, path, lbl in c0 + c1
    ]


def analyze_road_image_bytes(
    db: Session,
    user_id: Optional[str],
    filename: str,
    content: bytes,
    task_type: str = "accident_scene",
    target_class: Optional[int] = None,
    ground_truth_label: Optional[str] = None,
    experiment_id: Optional[str] = None,
    preloaded: Optional[tuple[torch.nn.Module, ModelRecord]] = None,
    run_detector: bool = True,
    commit: bool = True,
) -> ImageAnalysis:
    if task_type == "vehicle_damage":
        if len(content) > MAX_IMAGE:
            raise AppError("Image exceeds 8 MiB", status_code=413)
        try:
            rgb = decode_image(content)
        except (ValueError, OSError) as exc:
            raise AppError("Invalid vehicle damage image", status_code=422) from exc
        rgb.thumbnail((768, 768))
        model, rec = load_active_damage_model(db)
        gcam = run_gradcam_inference(
            model, rgb, target_class=target_class, class_names=DAMAGE_CLASSES,
            target_layer=model.layer4[-1], target_layer_name="layer4[-1]", transform=accident_eval_transforms,
        )
    elif task_type == "road_surface":
        rgb = validate_image_upload(filename, content)
        model, rec = preloaded if preloaded else load_active_cnn(db)
        gcam = run_gradcam_inference(
            model,
            rgb,
            target_class=target_class,
            class_names=IMAGE_CLASSES,
            target_layer=model.conv4,
            target_layer_name="conv4",
        )
    else:
        rgb = validate_image_upload(filename, content)
        model, rec = preloaded if preloaded else load_active_accident_cnn(db)
        gcam = run_gradcam_inference(
            model,
            rgb,
            target_class=target_class,
            class_names=ACCIDENT_CLASSES,
            target_layer=model.layer4[-1],
            target_layer_name="layer4[-1]",
            transform=accident_eval_transforms,
        )

    det_payload = {"image_sha256": hashlib.sha256(content).hexdigest(),
                   "gradcam_constant": gcam["is_constant_heatmap"]}
    ann_key = None
    if run_detector:
        try:
            det = detect_road_objects(rgb)
        except Exception:
            logging.getLogger(__name__).exception("Optional COCO object detection failed")
            det = {"status": "unavailable", "detections": []}
        det_payload.update({k: v for k, v in det.items() if k != "annotated_png"})
        if task_type == "accident_scene":
            try:
                road_model, road_rec = load_active_cnn(db)
                road_gcam = run_gradcam_inference(
                    road_model,
                    rgb,
                    class_names=IMAGE_CLASSES,
                    target_layer=road_model.conv4,
                    target_layer_name="conv4",
                )
                det_payload["road_surface_check"] = {
                    "model_name": f"{road_rec.name} (v{road_rec.version})",
                    "predicted_class": road_gcam["predicted_class"],
                    "confidence": road_gcam["confidence"],
                }
            except Exception:
                pass
        if "annotated_png" in det:
            uid_ann = uuid.uuid4().hex[:12]
            ann_key = f"images/annotated/{uid_ann}_detected.png"
            get_storage().put_bytes(ann_key, det["annotated_png"], content_type="image/png")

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
        task_type=task_type,
        object_detections=det_payload,
        annotated_image_path=ann_key,
        ground_truth_label=ground_truth_label,
        is_correct=is_correct,
        experiment_id=experiment_id,
        created_by=user_id,
    )
    db.add(row)
    if commit:
        db.commit()
        db.refresh(row)
    else:
        db.flush()
    PREDICTIONS_TOTAL.labels(kind=task_type).inc()
    return row


def run_batch_image_experiment(
    db: Session,
    user_id: Optional[str],
    name: str,
    task_type: str = "accident_scene",
    uploaded_items: Optional[List[Tuple[str, bytes]]] = None,
    use_heldout_test: bool = False,
) -> BatchImageExperiment:
    if task_type == "road_surface":
        model, rec = load_active_cnn(db)
        class_list = IMAGE_CLASSES
    else:
        model, rec = load_active_accident_cnn(db)
        class_list = ACCIDENT_CLASSES

    exp_id = str(uuid.uuid4())
    items_to_run: List[Tuple[str, bytes, Optional[str]]] = []

    if use_heldout_test:
        if task_type == "road_surface":
            _, _, test_s = get_image_splits(DEFAULT_IMAGE_ROOT, random_seed=42)
            dataset_source = "Held-Out Road Surface Test Split (data/images/train, 20% stratified)"
        else:
            _, _, test_s = get_accident_image_splits(DEFAULT_ACCIDENT_ROOT, random_seed=42)
            dataset_source = "Held-Out Accident Scene Test Split (hiennguyen9874/traffic-accident-detection, 20% stratified)"
        for path, lbl_idx in test_s:
            with open(path, "rb") as f:
                items_to_run.append((os.path.basename(path), f.read(), class_list[lbl_idx]))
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
                task_type=task_type,
                ground_truth_label=gt_label,
                experiment_id=exp_id,
                preloaded=(model, rec),
                run_detector=True,
            )
            processed_items.append({
                "analysis_id": row.id,
                "filename": row.original_filename,
                "ground_truth": gt_label,
                "predicted_class": row.predicted_class,
                "confidence": row.confidence,
                "is_correct": row.is_correct,
                "vehicles_detected": (row.object_detections or {}).get("counts", {}).get("vehicles_total", 0),
                "people_detected": (row.object_detections or {}).get("counts", {}).get("people", 0),
            })
            if gt_label is not None:
                y_true.append(class_list.index(gt_label))
                y_pred.append(class_list.index(row.predicted_class))
        except Exception:
            failed_count += 1

    metrics: dict = {"has_ground_truth": len(y_true) > 0, "task_type": task_type}
    if y_true:
        metrics.update(evaluate_predictions(np.array(y_true), np.array(y_pred), class_names=class_list))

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
        details={"total_processed": exp.total_processed, "task_type": task_type},
    )
    return exp
