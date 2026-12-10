"""Dataset management & EDA routes (/api/v1/datasets)."""

import io
from typing import List, Optional
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...db.models import Dataset, User
from ...db.session import get_db
from ...schemas import DatasetOut
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import Role, get_current_user, require_roles
from ...services.audit_service import log_audit_event
from ...services.dataset_service import (
    compute_dataset_eda,
    compute_dataset_hotspots,
    get_dataset_or_404,
    get_dataset_preview,
    ingest_dataset_bytes,
)
from ...storage.factory import get_storage

router = APIRouter(prefix="/datasets", tags=["Datasets"])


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
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
    _: None = Depends(rate_limit_dependency("upload", get_settings().RATE_LIMIT_UPLOAD_PER_MIN)),
):
    content = await file.read()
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
        is_synthetic=is_synthetic,
    )
    return DatasetOut.model_validate(ds)


@router.get("", response_model=List[DatasetOut])
def list_datasets(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(Dataset).order_by(Dataset.created_at.desc()).offset(offset).limit(limit).all()
    return [DatasetOut.model_validate(r) for r in rows]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return DatasetOut.model_validate(get_dataset_or_404(db, dataset_id))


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
        "is_synthetic": ds.is_synthetic,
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
    get_storage().delete(ds.file_path)
    db.delete(ds)
    db.commit()
    log_audit_event(db, "DATASET_DELETE", "dataset", user_id=user.id, resource_id=dataset_id)
    return {"message": "Dataset deleted"}
