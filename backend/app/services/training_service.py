"""Training job orchestration, background execution, cancellation, and model registration."""

import hashlib
import subprocess

import pandas as pd
import numpy as np
import threading
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.exceptions import AppError, NotFoundError
from ..core.metrics import ACTIVE_TRAINING_JOBS, TRAINING_JOBS_TOTAL
from ..db.models import Dataset, DatasetVersion, ModelRecord, TrainingJob, User
from ..db.session import SessionLocal
from ..ml.preprocessing import clean_and_validate_dataframe, prepare_stratified_splits, split_records, REVERSE_LABEL_MAPPING, parse_hour_column
from ..ml.schema_mapping import CsvMapping, combine_sources, is_leakage
from ..ml.trainer import serialize_joblib, train_single_tabular_model
from ..storage.factory import get_storage
from .audit_service import log_audit_event
from .dataset_service import _parse_csv_bytes, dataset_source_kind
from .experiment_settings import current_experiment_settings

_CANCEL_FLAGS: set[str] = set()


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, timeout=2)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def class_counts(frame):
    return {label: int((frame["__target__"] == index).sum()) for index, label in REVERSE_LABEL_MAPPING.items()}


def prepare_training_records(db, sources, features):
    frames, details, eligible = [], [], []
    for source in sources:
        dataset = db.get(Dataset, source["id"])
        raw = get_storage().get_bytes(dataset.file_path)
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"Original bytes differ from the registered hash for {dataset.name}")
        original = _parse_csv_bytes(raw)
        if source["mapping"]:
            frame = parse_hour_column(CsvMapping.model_validate(source["mapping"]).apply(original))
            allowed = [name for name in frame if not is_leakage(name) and not name.startswith("__")]
        else:
            frame, quality = clean_and_validate_dataframe(
                original, target_column=dataset.target_column, selected_features=dataset.selected_features or None,
            )
            allowed = [name for name in quality["selected_features"] if not is_leakage(name)]
        eligible.append(set(allowed))
        frames.append(frame)
        details.append({"name": dataset.name, "original_rows": len(original), "usable_rows": int(frame["__target__"].notna().sum()),
                        "class_counts": class_counts(frame)})
    common = sorted(set.intersection(*eligible))
    selected = features or common
    if not selected or not set(selected) <= set(common):
        raise ValueError("Selected predictors must be present and eligible in every dataset. Map equivalent columns and confirm their units.")
    for name in selected:
        kinds = {pd.api.types.is_numeric_dtype(frame[name]) for frame in frames if frame[name].notna().any()}
        if len(kinds) != 1:
            raise ValueError(f"Predictor '{name}' has incompatible types or contains no usable values. Review the mapping.")
    numeric = [name for name in selected if any(pd.api.types.is_numeric_dtype(frame[name]) for frame in frames if frame[name].notna().any())]
    combined = combine_sources(frames, selected)
    return combined, {"numeric_features": numeric, "categorical_features": [name for name in selected if name not in numeric],
                      "features": selected, "common": common}, details


def execute_training_job(job_id: str) -> None:
    db = SessionLocal()
    started = False
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if not job or job.status == "CANCELLED":
            return

        job.status = "RUNNING"
        job.started_at = datetime.now(timezone.utc)
        job.logs = [*job.logs, f"[{datetime.now(timezone.utc).isoformat()}] Training job started."]
        db.commit()
        ACTIVE_TRAINING_JOBS.inc()
        started = True

        ds = db.query(Dataset).filter(Dataset.id == job.dataset_id).first()
        if not ds:
            raise ValueError("Dataset no longer exists")

        sources = job.configuration.get("datasets") or [{
            "id": ds.id, "name": ds.name, "sha256": ds.file_hash, "mapping": None,
            "source_kind": dataset_source_kind(ds),
        }]
        df_clean, quality, _ = prepare_training_records(db, sources, job.configuration.get("features", []))
        features = quality["features"]
        seed = int(job.configuration.get("random_seed", 42))
        splits = prepare_stratified_splits(
            df_clean,
            numeric_cols=quality["numeric_features"],
            categorical_cols=quality["categorical_features"],
            random_seed=seed,
            group_matching_features=bool(features),
        )

        external = None
        external_source = job.configuration.get("external_dataset")
        if external_source:
            dataset = db.get(Dataset, external_source["id"])
            raw = get_storage().get_bytes(dataset.file_path)
            if hashlib.sha256(raw).hexdigest() != external_source["sha256"]:
                raise ValueError("External source bytes do not match the registered hash")
            frame = parse_hour_column(CsvMapping.model_validate(external_source["mapping"]).apply(_parse_csv_bytes(raw)))
            names = splits.raw_feature_cols
            if not set(names).issubset(frame.columns) or "__target__" not in frame or frame["__target__"].isna().any():
                raise ValueError("External data must map to all selected predictors and compatible severity labels")
            raw_features = frame[names].copy()
            for name in splits.numeric_cols:
                raw_features[name] = pd.to_numeric(raw_features[name], errors="raise")
            for name in splits.categorical_cols:
                raw_features[name] = raw_features[name].map(lambda value: str(value) if pd.notna(value) else np.nan)
            overlap = set(pd.util.hash_pandas_object(df_clean[names], index=False)).intersection(
                pd.util.hash_pandas_object(frame[names], index=False)
            )
            if overlap:
                raise ValueError("Exact mapped predictor rows overlap the external source")
            external = (splits.preprocessor.transform(raw_features).astype(np.float32),
                        frame["__target__"].to_numpy(dtype=np.int64))
        # Save preprocessing bundle once per job.
        prep_bundle = {
            "preprocessor": splits.preprocessor,
            "feature_names": splits.feature_names,
            "raw_feature_cols": splits.raw_feature_cols,
            "numeric_cols": splits.numeric_cols,
            "categorical_cols": splits.categorical_cols,
            "background_sample": splits.X_train[: min(100, len(splits.X_train))],
            "split_summary": splits.split_summary,
            "datasets": sources,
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
                db.refresh(job)
                if job.status == "CANCELLED":
                    raise InterruptedError("Training cancelled")
                overall = (idx + frac) / total_models
                job.progress = round(min(overall, 0.99), 3)
                job.logs = [*job.logs[-100:], f"[{mtype}] {msg}"]
                if ep_rec is not None:
                    job.epoch_history = [*job.epoch_history, {"model_type": mtype, **ep_rec}]
                db.commit()

            model_config = dict(job.configuration)
            tuning_trials = []
            if mtype == "haka" and model_config.get("tune_learning_rate"):
                base = model_config.get("learning_rate", 0.001)
                rates = sorted({max(0.00001, min(0.1, base * factor)) for factor in (0.5, 1, 2)})
                for trial_index, rate in enumerate(rates):
                    def tuning_progress(fraction, message, _record=None):
                        _cb((trial_index + fraction) / (2 * len(rates)), f"LR trial {rate:g}: {message}")
                    trial = train_single_tabular_model(
                        mtype, splits, {**model_config, "epochs": min(8, model_config["epochs"]), "learning_rate": rate},
                        progress_cb=tuning_progress, validation_only=True,
                    )
                    tuning_trials.append({"learning_rate": rate, **trial})
                winner = max(tuning_trials, key=lambda trial: (trial["val_macro_f1"], -trial["val_loss"]))
                model_config["learning_rate"] = winner["learning_rate"]
                model_config["tuning_trials"] = tuning_trials

            def final_progress(fraction, message, epoch=None):
                _cb(0.5 + fraction / 2 if tuning_trials else fraction, message, epoch)

            result = train_single_tabular_model(mtype, splits, model_config, progress_cb=final_progress, external=external)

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
                training_job_id=job.id,
                feature_names=splits.feature_names,
                artifact_path=art_key,
                preprocessing_path=prep_key,
                configuration={**model_config, "datasets": sources, "origin": job.configuration.get("origin", "bootstrap")},
                metrics={**result["metrics"], "split_summary": splits.split_summary, "comparison_id": job.id},
                random_seed=seed,
                git_commit=git_commit,
                training_duration_sec=result["duration_sec"],
                notes=f"Trained on dataset '{ds.name}' (split={splits.split_summary['strategy']})",
                status="INACTIVE",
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
        if job and job.status != "CANCELLED":
            job.status = "FAILED"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            job.logs = [*job.logs, f"ERROR: {exc}"]
            db.commit()
        TRAINING_JOBS_TOTAL.labels(model_type="tabular", status="FAILED").inc()
    finally:
        _CANCEL_FLAGS.discard(job_id)
        if started:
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
    _, defaults = current_experiment_settings(db)
    maximum = min(settings.MAX_CONCURRENT_TRAINING_JOBS, defaults.max_training_jobs)
    active_count = db.query(TrainingJob).filter(TrainingJob.status.in_(["PENDING", "QUEUED", "RUNNING"])).count()
    if active_count >= maximum:
        raise AppError(
            f"Maximum concurrent training jobs ({maximum}) reached. Try again later.",
            status_code=429,
        )

    source_ids = list(dict.fromkeys([dataset_id, *config.get("additional_dataset_ids", [])]))
    sources = []
    for source_id in source_ids:
        ds = db.get(Dataset, source_id)
        if not ds or ds.status == "ARCHIVED":
            raise NotFoundError("Training dataset not found")
        version = db.query(DatasetVersion).filter_by(dataset_id=ds.id).order_by(DatasetVersion.version.desc()).first()
        sources.append({"id": ds.id, "version_id": version.id if version else None,
                        "sha256": ds.file_hash, "name": ds.name,
                        "source_kind": dataset_source_kind(ds),
                        "mapping": version.preprocessing_config.get("mapping") if version else None})
    try:
        frame, quality, details = prepare_training_records(db, sources, config.get("features", []))
        split = split_records(frame, quality["numeric_features"], quality["categorical_features"],
                              config.get("random_seed", 42), True)
    except (ValueError, AppError) as exc:
        raise AppError(f"Training validation failed: {exc}", status_code=422) from exc
    config = {**config, "features": quality["features"], "data_validation": {
        "sources": details, "combined_rows": len(frame), "combined_classes": class_counts(frame),
        "split_classes": {name: class_counts(pd.DataFrame({"__target__": labels}))
                          for name, labels in zip(("train", "validation", "test"), split[3:6])},
    }}
    external_id = config.get("external_dataset_id")
    if external_id:
        external_ds = db.get(Dataset, external_id)
        if not external_ds or external_ds.status == "ARCHIVED":
            raise NotFoundError("External dataset not found")
        version = db.query(DatasetVersion).filter_by(dataset_id=external_id).order_by(DatasetVersion.version.desc()).first()
        if not version or not version.preprocessing_config.get("mapping") or not config.get("features"):
            raise AppError("External evaluation requires confirmed mapping and explicit shared features", status_code=422)
        if external_id in source_ids or external_ds.file_hash in {source["sha256"] for source in sources}:
            raise AppError("External source must be independent of training uploads", status_code=422)
        config["external_dataset"] = {
            "id": external_id, "version_id": version.id, "sha256": external_ds.file_hash,
            "name": external_ds.name, "mapping": version.preprocessing_config["mapping"],
            "source_kind": dataset_source_kind(external_ds),
        }
    config = {**config, "datasets": sources, "origin": "manual"}
    model_types = list(dict.fromkeys(model_types))

    job = TrainingJob(
        dataset_id=dataset_id,
        model_type=model_types[0] if len(model_types) == 1 else "tabular_benchmark",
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
    actor = db.get(User, user_id)
    if job.created_by != user_id and (not actor or actor.role != "ADMIN"):
        raise AppError("This job belongs to another user", status_code=403)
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
