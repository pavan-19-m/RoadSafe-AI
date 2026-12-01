"""Training job orchestration, background execution, cancellation, and model registration."""

import subprocess
import threading
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.exceptions import AppError, NotFoundError
from ..core.metrics import ACTIVE_TRAINING_JOBS, TRAINING_JOBS_TOTAL
from ..db.models import Dataset, DatasetVersion, ModelRecord, TrainingJob
from ..db.session import SessionLocal
from ..ml.preprocessing import clean_and_validate_dataframe, prepare_stratified_splits
from ..ml.trainer import serialize_joblib, train_single_tabular_model
from ..storage.factory import get_storage
from .audit_service import log_audit_event
from .dataset_service import load_dataset_dataframe

_CANCEL_FLAGS: set[str] = set()


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=2)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def execute_training_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if not job or job.status == "CANCELLED":
            return

        job.status = "RUNNING"
        job.started_at = datetime.now(timezone.utc)
        job.logs = [*job.logs, f"[{datetime.now(timezone.utc).isoformat()}] Training job started."]
        db.commit()
        ACTIVE_TRAINING_JOBS.inc()

        ds = db.query(Dataset).filter(Dataset.id == job.dataset_id).first()
        if not ds:
            raise ValueError("Dataset no longer exists")

        df_raw = load_dataset_dataframe(ds)
        df_clean, quality = clean_and_validate_dataframe(
            df_raw, target_column=ds.target_column, selected_features=ds.selected_features or None
        )
        seed = int(job.configuration.get("random_seed", 42))
        splits = prepare_stratified_splits(
            df_clean,
            numeric_cols=quality["numeric_features"],
            categorical_cols=quality["categorical_features"],
            random_seed=seed,
        )

        # Save preprocessing bundle once per job
        prep_bundle = {
            "preprocessor": splits.preprocessor,
            "feature_names": splits.feature_names,
            "raw_feature_cols": splits.raw_feature_cols,
            "numeric_cols": splits.numeric_cols,
            "categorical_cols": splits.categorical_cols,
            "background_sample": splits.X_train[: min(100, len(splits.X_train))],
            "split_summary": splits.split_summary,
        }
        prep_key = f"artifacts/preprocessors/{job.id}_preprocessor.joblib"
        get_storage().put_bytes(prep_key, serialize_joblib(prep_bundle))

        # Ensure DatasetVersion exists
        ds_ver = (
            db.query(DatasetVersion)
            .filter(DatasetVersion.dataset_id == ds.id)
            .order_by(DatasetVersion.version.desc())
            .first()
        )
        if not ds_ver:
            ds_ver = DatasetVersion(
                dataset_id=ds.id,
                version=1,
                file_hash=ds.file_hash,
                preprocessing_config={"selected_features": splits.raw_feature_cols},
                split_summary=splits.split_summary,
            )
            db.add(ds_ver)
            db.flush()
        else:
            ds_ver.split_summary = splits.split_summary

        model_types: List[str] = job.configuration.get("model_types") or [job.model_type]
        git_commit = _get_git_commit()
        total_models = len(model_types)

        for idx, mtype in enumerate(model_types):
            if job.id in _CANCEL_FLAGS:
                job.status = "CANCELLED"
                job.logs = [*job.logs, "Job cancelled by user."]
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
                return

            def _cb(frac: float, msg: str, ep_rec: Optional[dict] = None):
                overall = (idx + frac) / total_models
                job.progress = round(min(overall, 0.99), 3)
                job.logs = [*job.logs[-100:], f"[{mtype}] {msg}"]
                if ep_rec is not None:
                    job.epoch_history = [*job.epoch_history, {"model_type": mtype, **ep_rec}]
                db.commit()

            result = train_single_tabular_model(mtype, splits, job.configuration, progress_cb=_cb)

            # Determine next version number for this model name
            latest_m = (
                db.query(ModelRecord)
                .filter(ModelRecord.name == result["display_name"])
                .order_by(ModelRecord.version.desc())
                .first()
            )
            next_ver = (latest_m.version + 1) if latest_m else 1
            art_key = f"artifacts/models/{mtype}_v{next_ver}_{uuid.uuid4().hex[:8]}{result['artifact_ext']}"
            get_storage().put_bytes(art_key, result["artifact_bytes"])

            rec = ModelRecord(
                name=result["display_name"],
                model_type=mtype,
                architecture=result["architecture"],
                version=next_ver,
                dataset_version_id=ds_ver.id,
                training_job_id=job.id if total_models == 1 else None,
                feature_names=splits.feature_names,
                artifact_path=art_key,
                preprocessing_path=prep_key,
                configuration=job.configuration,
                metrics=result["metrics"],
                random_seed=seed,
                git_commit=git_commit,
                training_duration_sec=result["duration_sec"],
                notes=f"Trained on dataset '{ds.name}' (split={splits.split_summary['strategy']})",
                status="ACTIVE",
            )
            db.add(rec)
            db.commit()
            TRAINING_JOBS_TOTAL.labels(model_type=mtype, status="COMPLETED").inc()

        job.status = "COMPLETED"
        job.progress = 1.0
        job.completed_at = datetime.now(timezone.utc)
        job.logs = [*job.logs, "All requested models trained, evaluated on untouched test split, and registered."]
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if job:
            job.status = "FAILED"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            job.logs = [*job.logs, f"ERROR: {exc}"]
            db.commit()
        TRAINING_JOBS_TOTAL.labels(model_type="tabular", status="FAILED").inc()
    finally:
        _CANCEL_FLAGS.discard(job_id)
        ACTIVE_TRAINING_JOBS.dec()
        db.close()


def create_and_dispatch_training_job(
    db: Session,
    user_id: str,
    dataset_id: str,
    model_types: List[str],
    config: dict,
) -> TrainingJob:
    settings = get_settings()
    active_count = db.query(TrainingJob).filter(TrainingJob.status.in_(["PENDING", "QUEUED", "RUNNING"])).count()
    if active_count >= settings.MAX_CONCURRENT_TRAINING_JOBS:
        raise AppError(
            f"Maximum concurrent training jobs ({settings.MAX_CONCURRENT_TRAINING_JOBS}) reached. Try again later.",
            status_code=429,
        )

    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not ds:
        raise NotFoundError("Dataset not found")

    job = TrainingJob(
        dataset_id=dataset_id,
        model_type=",".join(model_types),
        configuration={**config, "model_types": model_types},
        status="QUEUED",
        progress=0.0,
        logs=["Training job queued."],
        epoch_history=[],
        created_by=user_id,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    log_audit_event(db, "TRAINING_START", "training_job", user_id=user_id, resource_id=job.id, details={"model_types": model_types})

    if settings.USE_CELERY_BROKER:
        from ..tasks.ml_tasks import run_tabular_training_task
        task = run_tabular_training_task.delay(job.id)
        job.celery_task_id = task.id
        db.commit()
    else:
        t = threading.Thread(target=execute_training_job, args=(job.id,), daemon=True)
        t.start()

    return job


def cancel_training_job(db: Session, job_id: str, user_id: str) -> TrainingJob:
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if not job:
        raise NotFoundError("Training job not found")
    if job.status in ("COMPLETED", "FAILED", "CANCELLED"):
        return job
    _CANCEL_FLAGS.add(job_id)
    job.status = "CANCELLED"
    job.completed_at = datetime.now(timezone.utc)
    job.logs = [*job.logs, "Cancellation requested."]
    db.commit()
    db.refresh(job)
    log_audit_event(db, "TRAINING_CANCEL", "training_job", user_id=user_id, resource_id=job.id)
    return job
