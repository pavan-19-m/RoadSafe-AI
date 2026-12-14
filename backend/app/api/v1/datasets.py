"""Dataset management & EDA routes (/api/v1/datasets)."""

import io
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import AppError
from ...ml.schema_mapping import CsvMapping
from ...db.models import Dataset, User
from ...db.session import get_db
from ...schemas import DatasetOut
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.audit_service import log_audit_event
from ...services.dataset_service import (
    _parse_csv_bytes,
    compute_dataset_eda,
    compute_dataset_hotspots,
    dataset_source_kind,
    get_dataset_or_404,
    get_dataset_preview,
    ingest_dataset_bytes,
)
from ...storage.factory import get_storage

router = APIRouter(prefix="/datasets", tags=["Datasets"])


def dataset_response(dataset):
    return DatasetOut.model_validate(dataset).model_copy(update={"is_synthetic": dataset_source_kind(dataset) == "synthetic"})


def _read_upload_sync(upload: UploadFile, max_bytes: int) -> bytes:
    chunks = bytearray()
    chunk_size = 1024 * 1024
    while True:
        chunk = upload.file.read(chunk_size)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > max_bytes:
            raise AppError(
                f"CSV file exceeds {get_settings().MAX_UPLOAD_SIZE_MB} MB limit",
                status_code=413,
            )
    return bytes(chunks)


async def _read_upload_async(upload: UploadFile, max_bytes: int) -> bytes:
    chunks = bytearray()
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > max_bytes:
            raise AppError(
                f"CSV file exceeds {get_settings().MAX_UPLOAD_SIZE_MB} MB limit",
                status_code=413,
            )
    return bytes(chunks)


@router.get("/limits")
def get_dataset_limits(_: User = Depends(get_current_user)):
    settings = get_settings()
    return {
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "max_dataset_rows": settings.MAX_DATASET_ROWS,
        "max_dataset_columns": settings.MAX_DATASET_COLUMNS,
        "allowed_extensions": [".csv", ".txt"],
    }


@router.post("/inspect-upload")
def inspect_upload(file: UploadFile = File(...), _: User = Depends(require_roles(Role.ADMIN, Role.ANALYST))):
    from ...security.upload_security import validate_csv_upload

    settings = get_settings()
    limit = settings.MAX_UPLOAD_SIZE_MB * 1024**2
    content = _read_upload_sync(file, limit)
    validate_csv_upload(file.filename or "upload.csv", content)
    frame = _parse_csv_bytes(content)
    if len(frame.columns) > settings.MAX_DATASET_COLUMNS:
        raise AppError(f"Dataset exceeds max column limit ({settings.MAX_DATASET_COLUMNS})", status_code=413)
    if len(frame) > settings.MAX_DATASET_ROWS:
        raise AppError(f"Dataset exceeds max row limit ({settings.MAX_DATASET_ROWS})", status_code=413)
    return {"rows": len(frame), "column_count": len(frame.columns), "columns": [
        {"name": name, "type": str(frame[name].dtype),
         "values": [str(value) for value in frame[name].dropna().unique()[:20]],
         "distinct": int(frame[name].nunique())}
        for name in frame.columns
    ]}


@router.post("", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(default="Uploaded Accident Dataset"),
    description: Optional[str] = Form(default=None),
    source: Optional[str] = Form(default=None),
    source_url: Optional[str] = Form(default=None),
    license_name: Optional[str] = Form(default=None),
    target_column: Optional[str] = Form(default=None),
    is_synthetic: bool = Form(default=False),
    mapping: Optional[str] = Form(None),
    source_kind: str = Form("unknown", pattern="^(real|synthetic|unknown)$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("upload", get_settings().RATE_LIMIT_UPLOAD_PER_MIN)),
):
    content = await _read_upload_async(file, get_settings().MAX_UPLOAD_SIZE_MB * 1024**2)
    try:
        profile = CsvMapping.model_validate_json(mapping) if mapping else None
    except ValueError as exc:
        raise AppError(str(exc), status_code=400) from exc
    ds = ingest_dataset_bytes(
        db=db,
        owner_id=user.id,
        filename=file.filename or "dataset.csv",
        content=content,
        name=name,
        description=description,
        source=source,
        source_url=source_url,
        license_name=license_name,
        target_column=target_column,
        is_synthetic=is_synthetic or source_kind == "synthetic",
        source_kind=source_kind,
        mapping=profile,
    )
    return dataset_response(ds)


@router.get("", response_model=List[DatasetOut])
def list_datasets(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(Dataset).filter(Dataset.status != "ARCHIVED").order_by(Dataset.created_at.desc()).offset(offset).limit(limit).all()
    return [dataset_response(r) for r in rows]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return dataset_response(get_dataset_or_404(db, dataset_id))


@router.get("/{dataset_id}/preview")
def preview_dataset(
    dataset_id: str,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return get_dataset_preview(db, dataset_id, limit=limit, offset=offset)


@router.get("/{dataset_id}/quality")
def dataset_quality(dataset_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    ds = get_dataset_or_404(db, dataset_id)
    return {
        "dataset_id": ds.id,
        "name": ds.name,
        "row_count": ds.row_count,
        "column_count": ds.column_count,
        "file_hash": ds.file_hash,
        "is_synthetic": dataset_source_kind(ds) == "synthetic",
        "quality_summary": ds.quality_summary,
    }


@router.get("/{dataset_id}/analysis")
def dataset_analysis(
    dataset_id: str,
    feature: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return compute_dataset_eda(db, dataset_id, feature=feature)


@router.get("/{dataset_id}/hotspots")
def dataset_hotspots(
    dataset_id: str,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    return compute_dataset_hotspots(db, dataset_id)


@router.get("/{dataset_id}/download")
def download_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    ds = get_dataset_or_404(db, dataset_id)
    raw = get_storage().get_bytes(ds.file_path)
    return StreamingResponse(
        io.BytesIO(raw),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{ds.name}.csv"'},
    )


@router.delete("/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    ds = get_dataset_or_404(db, dataset_id)
    if user.role != Role.ADMIN.value and ds.owner_id != user.id:
        raise AppError("Dataset belongs to another user", status_code=403)
    ds.status = "ARCHIVED"
    db.commit()
    log_audit_event(db, "DATASET_DELETE", "dataset", user_id=user.id, resource_id=dataset_id)
    return {"message": "Dataset archived"}
