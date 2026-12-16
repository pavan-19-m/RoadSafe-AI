"""Persist image training runs and load the selected damage model on demand."""

import hashlib
import io
from datetime import datetime, timezone
from time import perf_counter

import torch

from ..core.exceptions import AppError
from ..ml.accident_cnn import build_accident_resnet18
from ..ml.damage_archive import DAMAGE_CLASSES
from ..db.models import ModelRecord, TrainingJob
from ..db.session import SessionLocal
from ..ml.damage_cnn import train_damage
from ..ml.trainer import serialize_torch_checkpoint
from ..storage.factory import get_storage

DAMAGE_MODEL = "vehicle_damage_resnet18"


def load_active_damage_model(db):
    record = db.query(ModelRecord).filter_by(model_type=DAMAGE_MODEL, status="ACTIVE").order_by(
        ModelRecord.version.desc()).first()
    if not record:
        raise AppError("Severity model not trained or no evaluated version is active", status_code=409)
    raw = get_storage().get_bytes(record.artifact_path)
    checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != DAMAGE_CLASSES or checkpoint["preprocessing"] != "resnet18-imagenet-224-v1":
        raise AppError("Checkpoint metadata is incompatible", status_code=500)
    model = build_accident_resnet18(len(DAMAGE_CLASSES), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model, record


def execute_damage_job(job_id):
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        if not job or job.status != "QUEUED":
            return
        job.status = "RUNNING"
        job.started_at = datetime.now(timezone.utc)
        db.commit()
        started = perf_counter()
        try:
            config = job.configuration
            storage = get_storage()
            content = storage.get_bytes(config["archive_key"])
            if hashlib.sha256(content).hexdigest() != config["archive_sha256"]:
                raise ValueError("Uploaded archive hash mismatch")
            backbone = config["backbone"]
            state = None
            if backbone:
                raw = storage.get_bytes(backbone["artifact_path"])
                state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"]

            def cancelled():
                db.refresh(job)
                return job.status == "CANCELLED"

            def progress(fraction, epoch):
                if not cancelled():
                    job.progress = min(fraction, 0.99)
                    job.epoch_history = [*job.epoch_history, epoch]
                    db.commit()

            try:
                result = train_damage(content, config["train"], config["validation"], config["epochs"],
                                      config["random_seed"], cancelled, progress, state,
                                      batch_size=config.get("batch_size", 16), learning_rate=config.get("learning_rate", 0.0001),
                                      patience=config.get("patience", 5), fine_tune=config.get("fine_tune", False))
            except OSError as exc:
                if backbone is None:
                    raise RuntimeError("ResNet18 ImageNet weights are unavailable. Cache the official weights or activate a compatible accident scene checkpoint, then retry.") from exc
                raise
            if result is None or cancelled():
                return
            checkpoint, metrics = result
            metrics.update({"scope": "development validation", "split_counts": config["counts"]})
            key = f"artifacts/models/{DAMAGE_MODEL}_{job.id}.pt"
            storage.put_bytes(key, serialize_torch_checkpoint(checkpoint))
            latest = db.query(ModelRecord).filter_by(model_type=DAMAGE_MODEL).order_by(ModelRecord.version.desc()).first()
            db.add(ModelRecord(
                name="Vehicle Damage Severity", model_type=DAMAGE_MODEL,
                architecture="ResNet18 transfer backbone + three-class head",
                version=latest.version + 1 if latest else 1, training_job_id=job.id,
                artifact_path=key, configuration=config, metrics=metrics,
                random_seed=config["random_seed"], status="INACTIVE",
                training_duration_sec=perf_counter() - started,
            ))
            job.status, job.progress = "COMPLETED", 1.0
            job.logs = [*job.logs, "Validation complete. Activate the saved model before inference."]
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        except Exception as exc:
            db.rollback()
            db.refresh(job)
            if job.status != "CANCELLED":
                job.status, job.error_message = "FAILED", str(exc)
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
