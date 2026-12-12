"""Restore verified bundled RoadSafe AI runtime resources."""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path, PurePosixPath

from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..db.models import (
    User,
    Dataset,
    DatasetVersion,
    TrainingJob,
    ModelRecord,
)
from ..storage.factory import get_storage


logger = logging.getLogger(__name__)

BUNDLE_ROOT = (
    Path(__file__).resolve().parents[3]
    / "bundled_runtime"
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_manifest(filename: str) -> dict:
    path = BUNDLE_ROOT / filename

    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)

    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported manifest version: {filename}"
        )

    return manifest


def _safe_path(key: str) -> Path:
    relative = PurePosixPath(key)

    if (
        relative.is_absolute()
        or ".." in relative.parts
        or "\\" in key
        or ":" in key
        or not relative.parts
    ):
        raise ValueError(f"Invalid storage key: {key}")

    path = (BUNDLE_ROOT / key).resolve()

    if not path.is_relative_to(BUNDLE_ROOT.resolve()):
        raise ValueError(f"Unsafe bundle path: {key}")

    return path


def _convert_dates(record: dict) -> dict:
    result = dict(record)

    for field in (
        "created_at",
        "started_at",
        "completed_at",
    ):
        value = result.get(field)

        if isinstance(value, str):
            result[field] = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

    return result


def restore_bundled_runtime(db: Session) -> None:
    """Restore the portable baseline on an empty runtime."""

    settings = get_settings()

    # Keep automated tests independent of bundled data.
    if settings.APP_ENV.lower() == "test":
        return

    if not BUNDLE_ROOT.exists():
        logger.info("No portable runtime bundle found")
        return

    # Never overwrite an existing user's runtime.
    for table in (
        ModelRecord,
        Dataset,
        DatasetVersion,
        TrainingJob,
    ):
        if db.query(table).first() is not None:
            logger.info(
                "Existing runtime detected; "
                "automatic baseline restoration skipped"
            )
            return

    model_manifest = _read_manifest(
        "model_registry.json"
    )

    training_manifest = _read_manifest(
        "training_registry.json"
    )

    models = model_manifest["models"]
    datasets = training_manifest["datasets"]
    versions = training_manifest["dataset_versions"]
    jobs = training_manifest["training_jobs"]

    files = dict(model_manifest["files"])

    for key, metadata in training_manifest["files"].items():
        if key in files and files[key] != metadata:
            raise ValueError(
                f"Conflicting file metadata: {key}"
            )

        files[key] = metadata

    if (
        len(models) != 12
        or len(datasets) != 9
        or len(versions) != 9
        or len(jobs) != 6
        or len(files) != 29
    ):
        raise ValueError(
            "Portable runtime inventory is incomplete"
        )

    dataset_ids = {row["id"] for row in datasets}
    version_ids = {row["id"] for row in versions}
    job_ids = {row["id"] for row in jobs}

    for row in versions:
        if row["dataset_id"] not in dataset_ids:
            raise ValueError("Missing dataset relationship")

    for row in jobs:
        if (
            row.get("dataset_id")
            and row["dataset_id"] not in dataset_ids
        ):
            raise ValueError(
                "Missing training dataset relationship"
            )

    for row in models:
        if (
            row.get("dataset_version_id")
            and row["dataset_version_id"] not in version_ids
        ):
            raise ValueError("Missing model dataset version")

        if (
            row.get("training_job_id")
            and row["training_job_id"] not in job_ids
        ):
            raise ValueError("Missing model training job")

        for field in (
            "artifact_path",
            "preprocessing_path",
        ):
            key = row.get(field)

            if key and key not in files:
                raise ValueError(
                    f"Missing model file reference: {key}"
                )

    for row in datasets:
        if row["file_path"] not in files:
            raise ValueError("Missing dataset file reference")

    # Validate every bundled file before restoring anything.
    for key, metadata in files.items():
        path = _safe_path(key)

        if not path.is_file():
            raise FileNotFoundError(key)

        if path.stat().st_size != metadata["size_bytes"]:
            raise ValueError(f"File size mismatch: {key}")

        if _sha256(path.read_bytes()) != metadata["sha256"]:
            raise ValueError(f"Checksum mismatch: {key}")

    owner = (
        db.query(User)
        .filter(
            User.role == "ADMIN",
            User.is_active.is_(True),
        )
        .order_by(User.created_at)
        .first()
    )

    if owner is None:
        raise RuntimeError(
            "An active local administrator is required"
        )

    storage = get_storage()

    # Check for conflicts before writing any storage objects.
    for key, metadata in files.items():
        if storage.exists(key):
            if (
                _sha256(storage.get_bytes(key))
                != metadata["sha256"]
            ):
                raise ValueError(
                    f"Existing storage conflict: {key}"
                )

    try:
        for key, metadata in files.items():
            if not storage.exists(key):
                storage.put_bytes(
                    key,
                    _safe_path(key).read_bytes(),
                )

            if (
                _sha256(storage.get_bytes(key))
                != metadata["sha256"]
            ):
                raise ValueError(
                    f"Restored checksum mismatch: {key}"
                )

        for row in datasets:
            values = _convert_dates(row)
            values["owner_id"] = owner.id

            db.add(Dataset(**values))

        db.flush()

        for row in versions:
            db.add(
                DatasetVersion(**_convert_dates(row))
            )

        db.flush()

        for row in jobs:
            values = _convert_dates(row)
            values["created_by"] = owner.id
            values["celery_task_id"] = None
            values["logs"] = [
                "Imported historical training metadata "
                "from the portable runtime bundle."
            ]

            if values["status"] in (
                "RUNNING",
                "QUEUED",
                "PENDING",
            ):
                values["status"] = "INTERRUPTED"

            db.add(TrainingJob(**values))

        db.flush()

        for row in models:
            db.add(
                ModelRecord(**_convert_dates(row))
            )

        db.flush()
        db.commit()

        logger.info(
            "Portable runtime restored: "
            "%s models, %s datasets, %s jobs, %s files",
            len(models),
            len(datasets),
            len(jobs),
            len(files),
        )

    except Exception:
        db.rollback()
        logger.exception("Portable runtime restoration failed")
        raise
