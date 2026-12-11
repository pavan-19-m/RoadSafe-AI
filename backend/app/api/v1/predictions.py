"""Severity prediction routes (/api/v1/predictions)."""

import json
import uuid
from datetime import datetime, timezone
from threading import Lock, Thread
from collections import defaultdict
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pydantic import ValidationError
import hashlib
import time
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import AppError, NotFoundError
from ...db.models import Prediction, TrainingJob, User
from ...db.session import SessionLocal, get_db
from ...schemas import PredictionRequest
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.model_service import (
    feature_schema, load_registered_model_and_preprocessor, predict_single, resolve_model_record,
    prepare_prediction_input, persist_prediction,
)
from ...ml.schema_mapping import CsvMapping
from ...ml.shap_explainer import local_explainer
from ...ml.preprocessing import REVERSE_LABEL_MAPPING
from ...ml.evaluator import evaluate_predictions
from ...services.experiment_settings import current_experiment_settings
from ...services.dataset_service import _parse_csv_bytes
from ...security.upload_security import validate_csv_upload
from ...storage.factory import get_storage

router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("")
def create_prediction(
    payload: PredictionRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("predict", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    _, defaults = current_experiment_settings(db)
    return predict_single(
        db=db,
        user_id=user.id,
        features=payload.features,
        model_id=payload.model_id,
        model_type=payload.model_type,
        include_shap=payload.include_shap,
        shap_budget=defaults.shap_samples,
    )


@router.get("/schema/{model_id}")
def prediction_schema(model_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    record = resolve_model_record(db, model_id=model_id)
    _, bundle = load_registered_model_and_preprocessor(record)
    return {"model_id": record.id, "model_version": record.version, "features": feature_schema(bundle)}


@router.post("/batch")
def batch_predict(
    file: UploadFile = File(...),
    mapping: str = Form("{}"),
    model_id: str | None = Query(None),
    model_type: str = Query(default="haka"),
    include_shap: bool = Query(True),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("predict", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    settings = get_settings()
    raw = file.file.read(settings.MAX_UPLOAD_SIZE_MB * 1024**2 + 1)
    validate_csv_upload(file.filename or "upload.csv", raw)
    try:
        df = CsvMapping.model_validate_json(mapping).apply(_parse_csv_bytes(raw))
    except (ValueError, ValidationError) as exc:
        raise AppError(str(exc), status_code=400) from exc
    if len(df) == 0:
        raise AppError("Uploaded CSV has zero rows", status_code=400)
    if len(df) > settings.MAX_BATCH_PREDICTION_ROWS:
        raise AppError(f"Batch prediction limited to {settings.MAX_BATCH_PREDICTION_ROWS} rows", status_code=413)
    rec = resolve_model_record(db, model_id=model_id, model_type=model_type)

    _, defaults = current_experiment_settings(db)
    if not include_shap:
        return run_fast_batch(db, user.id, df, rec, raw)
    return run_batch(db, user.id, df, rec, raw, include_shap, shap_budget=defaults.shap_samples)


def run_fast_batch(db, user_id, df, rec, raw):
    import numpy as np

    started = time.perf_counter()
    model, bundle = load_registered_model_and_preprocessor(rec)

    if bundle is None:
        raise AppError("Frozen preprocessing artifact unavailable", status_code=409)

    digest = hashlib.sha256(raw).hexdigest()
    structural = {field["name"] for field in feature_schema(bundle)}

    if "time" in df.columns:
        structural.discard("hour")

    coverage = structural.intersection(df.columns)

    if structural and len(coverage) / len(structural) < 0.5:
        raise AppError(
            "CSV maps to fewer than half of the model inputs. Review aliases and feature coverage.",
            status_code=422,
        )

    results = []
    pending = []
    actual_indices = []
    predicted_indices = []

    if hasattr(model, "classes_") and list(model.classes_) != [0, 1, 2]:
        raise AppError("Incompatible model class ordering", status_code=409)

    def flush():
        if not pending:
            return

        try:
            matrix = np.vstack([entry[5] for entry in pending])
            probabilities = np.asarray(model.predict_proba(matrix))
        except (ArithmeticError, ValueError):
            # Fall back before persistence to avoid duplicate records.
            probabilities = np.vstack([
                np.asarray(model.predict_proba(entry[5]))
                for entry in pending
            ])

        if probabilities.shape != (len(pending), 3):
            raise AppError("Unexpected model probability shape", status_code=500)

        if not np.isfinite(probabilities).all():
            raise AppError("Non-finite model probabilities", status_code=500)

        for entry, probs in zip(pending, probabilities):
            item, values, actual, fields, warnings, _ = entry

            pred_idx = int(np.argmax(probs))
            pred_label = REVERSE_LABEL_MAPPING[pred_idx]

            prob_dict = {
                REVERSE_LABEL_MAPPING[i]: float(probs[i])
                for i in range(3)
            }

            context = {
                "inference_dataset_sha256": digest,
                "row_id": item["row_id"],
            }

            result = persist_prediction(
                db, user_id, rec, bundle, values,
                fields, warnings, pred_label, prob_dict,
                {}, {}, context,
            )

            actual_label = (
                REVERSE_LABEL_MAPPING[int(actual)]
                if actual is not None else None
            )

            item.update(
                result,
                confidence=prob_dict[pred_label],
                status="predicted",
                actual_label=actual_label,
                correct=pred_label == actual_label if actual_label else None,
                explanation_status="unavailable",
            )

            if actual_label is not None:
                actual_indices.append(int(actual))
                predicted_indices.append(pred_idx)

        pending.clear()

    for index, row_values in enumerate(
        df.itertuples(index=False, name=None), start=1
    ):
        row = dict(zip(df.columns, row_values))
        actual = row.pop("__target__", None)

        item = {
            "row_id": f"{digest}:{index}",
            "source_row": index,
            "row_index": index - 1,
            "model_version": rec.version,
        }

        results.append(item)

        values = {
            key: value for key, value in row.items()
            if pd.notna(value)
        }

        if actual is not None and pd.isna(actual):
            item.update(
                status="rejected",
                reason="Missing or unmapped injury label",
            )
            continue

        try:
            prepared, fields, warnings = prepare_prediction_input(
                values, bundle
            )

            transformed = bundle["preprocessor"].transform(
                prepared
            ).astype(np.float32)

        except AppError as exc:
            item.update(status="rejected", reason=str(exc))
            continue

        pending.append(
            (item, values, actual, fields, warnings, transformed)
        )

        if len(pending) >= 128:
            flush()

    flush()

    evaluated = (
        evaluate_predictions(actual_indices, predicted_indices)
        if actual_indices else None
    )

    return {
        "count": len(results),
        "class_summaries": {},
        "model_id": rec.id,
        "model_name": rec.name,
        "model_version": rec.version,
        "model_type": rec.model_type,
        "dataset_sha256": digest,
        "duration_sec": time.perf_counter() - started,
        "predictions": results,
        "metrics": evaluated,
    }


def run_batch(db, user_id, df, rec, raw, include_shap, progress=None, shap_budget=64, previous_rows=None):
    started = time.perf_counter()
    model, bundle = load_registered_model_and_preprocessor(rec)
    if bundle is None:
        raise AppError("Frozen preprocessing artifact unavailable", status_code=409)
    digest = hashlib.sha256(raw).hexdigest()
    background = bundle.get("background_sample")
    explainer = local_explainer(model, background) if include_shap and background is not None else None
    structural = {field["name"] for field in feature_schema(bundle)}
    if "time" in df.columns:
        structural.discard("hour")
    coverage = structural.intersection(df.columns)
    if structural and len(coverage) / len(structural) < 0.5:
        raise AppError("CSV maps to fewer than half of the model inputs. Review aliases and feature coverage.", status_code=422)
    cache = {}
    class_totals = defaultdict(lambda: defaultdict(float))
    class_counts = defaultdict(int)
    results, actual_indices, predicted_indices = list(previous_rows or []), [], []
    completed = len(results)
    for index, values in enumerate(df.itertuples(index=False, name=None), start=1):
        if index <= completed:
            continue
        if progress:
            progress(index - 1, len(df), results)
        row = dict(zip(df.columns, values))
        actual = row.pop("__target__", None)
        item = {"row_id": f"{digest}:{index}", "source_row": index, "row_index": index - 1, "model_version": rec.version}
        results.append(item)
        values = {key: value for key, value in row.items() if pd.notna(value)}
        context = {"inference_dataset_sha256": digest, "row_id": item["row_id"]}
        if actual is not None and pd.isna(actual):
            item.update(status="rejected", reason="Missing or unmapped injury label")
            continue
        try:
            result = predict_single(db, user_id, values, model_id=rec.id,
                                    include_shap=explainer is not None, loaded=(model, bundle), explainer=explainer,
                                    source_context=context, explanation_cache=cache, shap_budget=shap_budget)
        except AppError as exc:
            item.update(status="rejected", reason=str(exc))
            continue
        except (ArithmeticError, ValueError) as exc:
            db.rollback()
            result = predict_single(db, user_id, values, model_id=rec.id, include_shap=False, loaded=(model, bundle), source_context=context)
            item.update(explanation_error=str(exc))
        result["confidence"] = float(result["probabilities"][result["predicted_severity"]])
        actual_label = REVERSE_LABEL_MAPPING[int(actual)] if actual is not None and pd.notna(actual) else None
        item.update(result, status="predicted", actual_label=actual_label, correct=(
            result["predicted_severity"] == actual_label if actual_label else None
        ), explanation_status=(
            "complete" if result["explanation"].get("classes") else "failed" if "explanation_error" in item else "unavailable"
        ))
    if progress:
        progress(len(df), len(df), results)
    class_indices = {label: index for index, label in REVERSE_LABEL_MAPPING.items()}
    for item in results:
        for class_index, attribution in item.get("explanation", {}).get("classes", {}).items():
            class_label = REVERSE_LABEL_MAPPING[int(class_index)]
            class_counts[class_label] += 1
            for contribution in attribution["all_contributions"]:
                class_totals[class_label][contribution["feature"]] += abs(contribution["shap_value"])
        if item.get("actual_label"):
            actual_indices.append(class_indices[item["actual_label"]])
            predicted_indices.append(class_indices[item["predicted_severity"]])
    evaluated = evaluate_predictions(actual_indices, predicted_indices) if actual_indices else None
    summaries = {
        key: {"samples": class_counts[key], "features": sorted(
            [{"name": name, "mean_absolute_shap": total / class_counts[key]} for name, total in totals.items()],
            key=lambda row: row["mean_absolute_shap"], reverse=True,
        )}
        for key, totals in class_totals.items()
    }
    return {"count": len(results), "class_summaries": summaries, "model_id": rec.id, "model_name": rec.name, "model_version": rec.version, "model_type": rec.model_type, "dataset_sha256": digest,
            "duration_sec": time.perf_counter() - started, "predictions": results, "metrics": evaluated}


_batch_lock = Lock()


@router.post("/batch-jobs", status_code=202)
def start_batch_job(
    model_id: str, file: UploadFile = File(...), mapping: str = Form("{}"),
    db: Session = Depends(get_db), user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("batch", get_settings().RATE_LIMIT_PREDICT_PER_MIN)),
):
    settings = get_settings()
    content = file.file.read(settings.MAX_UPLOAD_SIZE_MB * 1024**2 + 1)
    validate_csv_upload(file.filename or "upload.csv", content)
    try:
        profile = CsvMapping.model_validate_json(mapping)
        frame = profile.apply(_parse_csv_bytes(content))
    except ValueError as exc:
        raise AppError(str(exc), status_code=400) from exc
    if not 1 <= len(frame) <= settings.MAX_BATCH_PREDICTION_ROWS:
        raise AppError(f"Provide 1 to {settings.MAX_BATCH_PREDICTION_ROWS} CSV rows", status_code=422)
    model = resolve_model_record(db, model_id=model_id)
    version, defaults = current_experiment_settings(db)
    with _batch_lock:
        active = db.query(TrainingJob).filter_by(model_type="batch_shap").filter(
            TrainingJob.status.in_(["QUEUED", "RUNNING"])).count()
        if active:
            raise AppError("A batch prediction job is already running", status_code=429)
        key = f"datasets/inference/{uuid.uuid4().hex}.csv"
        get_storage().put_bytes(key, content, content_type="text/csv")
        job = TrainingJob(
            model_type="batch_shap", created_by=user.id, status="QUEUED",
            configuration={"model_id": model.id, "model_version": model.version, "source_key": key,
                           "mapping": profile.model_dump(), "rows": len(frame), "settings_version": version,
                           "shap_budget": defaults.shap_samples, "chunk_size": defaults.shap_chunk_size,
                           "dataset_sha256": hashlib.sha256(content).hexdigest()},
            logs=["Batch prediction queued."], epoch_history=[],
        )
        db.add(job)
        db.commit()
        job_id = job.id
        Thread(target=execute_batch_job, args=(job_id,), daemon=True).start()
    return {"job_id": job_id}


def execute_batch_job(job_id):
    with SessionLocal() as db:
        job = db.get(TrainingJob, job_id)
        if not job or job.status != "QUEUED":
            return
        job.status = "RUNNING"
        job.started_at = datetime.now(timezone.utc)
        db.commit()
        try:
            config = job.configuration
            storage = get_storage()
            raw = storage.get_bytes(config["source_key"])
            if hashlib.sha256(raw).hexdigest() != config["dataset_sha256"]:
                raise ValueError("Inference file hash mismatch")
            frame = CsvMapping.model_validate(config["mapping"]).apply(_parse_csv_bytes(raw))

            size = config.get("chunk_size", 20)
            saved_rows = []
            prefix = f"reports/batch/{job.id}"
            for start in range(0, len(frame), size):
                chunk = f"{prefix}/rows_{start}.json"
                if not storage.exists(chunk):
                    break
                saved_rows.extend(json.loads(storage.get_bytes(chunk)))
            saved = len(saved_rows)

            def progress(done, total, rows):
                nonlocal saved
                if done > saved and (done % size == 0 or done == total):
                    storage.put_bytes(f"{prefix}/rows_{saved}.json",
                                      json.dumps(rows[saved:done], default=str, allow_nan=False).encode(),
                                      content_type="application/json")
                    saved = done
                db.refresh(job)
                if job.status == "CANCELLED":
                    raise InterruptedError("Batch cancelled; resume from saved chunks")
                if done % size == 0 or done == total:
                    job.progress = min(done / total, 0.99)
                    db.commit()

            rec = resolve_model_record(db, model_id=config["model_id"])
            result = run_batch(db, job.created_by, frame, rec, raw, True, progress=progress,
                               shap_budget=config.get("shap_budget", 64), previous_rows=saved_rows)
            result_key = f"reports/batch/{job.id}.json"
            storage.put_bytes(result_key, json.dumps(result, default=str, allow_nan=False).encode(), content_type="application/json")
            job.configuration = {**config, "result_key": result_key}
            job.progress, job.status = 1, "COMPLETED"
        except Exception as exc:
            db.rollback()
            db.refresh(job)
            if job.status != "CANCELLED":
                job.status, job.error_message = "FAILED", str(exc)
        job.completed_at = datetime.now(timezone.utc)
        db.commit()


@router.post("/batch-jobs/{job_id}/resume", status_code=202)
def resume_batch(job_id: str, db: Session = Depends(get_db),
                 user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST))):
    with _batch_lock:
        job = db.get(TrainingJob, job_id)
        if not job or job.model_type != "batch_shap" or (job.created_by != user.id and user.role != Role.ADMIN.value):
            raise NotFoundError("Batch job not found")
        if job.status not in {"FAILED", "CANCELLED", "INTERRUPTED"}:
            raise AppError("Only interrupted, cancelled or failed jobs can resume", status_code=409)
        if db.query(TrainingJob).filter_by(model_type="batch_shap").filter(TrainingJob.status.in_(["QUEUED", "RUNNING"])).count():
            raise AppError("A batch job is already running", status_code=429)
        job.status, job.error_message, job.completed_at = "QUEUED", None, None
        job.logs = [*job.logs, "Resume requested. Reusing persisted chunks."]
        db.commit()
        Thread(target=execute_batch_job, args=(job_id,), daemon=True).start()
    return {"job_id": job_id}


@router.get("/batch-jobs/{job_id}")
def batch_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    job = db.get(TrainingJob, job_id)
    if not job or job.model_type != "batch_shap" or (job.created_by != user.id and user.role != Role.ADMIN.value):
        raise NotFoundError("Batch job not found")
    key = job.configuration.get("result_key")
    return {"status": job.status, "progress": job.progress, "error_message": job.error_message,
            "result": json.loads(get_storage().get_bytes(key)) if key else None}


@router.get("")
def list_predictions(
    limit: int = Query(default=30, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(Prediction).order_by(Prediction.created_at.desc()).offset(offset).limit(limit).all()
    return [
        {
            "id": r.id,
            "model_id": r.model_id,
            "model_name": r.model_name,
            "predicted_class": r.predicted_class,
            "probabilities": r.probabilities,
            "input_data": r.input_data,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/{prediction_id}")
def get_prediction(prediction_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if not r:
        raise NotFoundError("Prediction not found")
    return {
        "id": r.id,
        "model_id": r.model_id,
        "model_name": r.model_name,
        "predicted_class": r.predicted_class,
        "probabilities": r.probabilities,
        "input_data": r.input_data,
        "explanation_data": r.explanation_data,
        "created_at": r.created_at,
    }
