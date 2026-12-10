"""Report generation & download routes (/api/v1/reports)."""

import csv
import io
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from ...core.exceptions import NotFoundError
from ...db.models import Report, User
from ...db.session import get_db
from ...schemas import ReportCreateRequest
from ...security.rbac import Role, get_current_user, require_roles
from ...services.report_service import generate_evaluation_report
from ...storage.factory import get_storage

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.post("", status_code=201)
def create_report(
    payload: ReportCreateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(Role.ADMIN, Role.ANALYST)),
):
    rep = generate_evaluation_report(
        db=db,
        user_id=user.id,
        title=payload.title,
        report_type=payload.report_type,
        dataset_id=payload.dataset_id,
    )
    return {
        "id": rep.id,
        "title": rep.title,
        "report_type": rep.report_type,
        "format": rep.format,
        "summary_data": rep.summary_data,
        "created_at": rep.created_at,
    }


@router.get("")
def list_reports(
    limit: int = Query(default=30, ge=1, le=100),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    rows = db.query(Report).order_by(Report.created_at.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "title": r.title,
            "report_type": r.report_type,
            "format": r.format,
            "summary_data": r.summary_data,
            "created_at": r.created_at,
        }
        for r in rows
    ]


@router.get("/{report_id}")
def get_report(report_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(Report).filter(Report.id == report_id).first()
    if not r:
        raise NotFoundError("Report not found")
    content = get_storage().get_bytes(r.file_path).decode("utf-8")
    return {
        "id": r.id,
        "title": r.title,
        "report_type": r.report_type,
        "content": content,
        "summary_data": r.summary_data,
        "created_at": r.created_at,
    }


@router.get("/{report_id}/download")
def download_report(report_id: str, output_format: str = Query("markdown", pattern="^(markdown|csv)$"),
                    db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    r = db.query(Report).filter(Report.id == report_id).first()
    if not r:
        raise NotFoundError("Report not found")
    if output_format == "csv":
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["model", "version", "training_job", "comparison_run", "accuracy", "macro_f1", "weighted_f1", "evaluation_rows"])
        for model in r.summary_data.get("models", []):
            metrics = model.get("metrics", {})
            writer.writerow([model.get("name"), model.get("version"), model.get("training_job_id"),
                             metrics.get("comparison_id"), metrics.get("accuracy"), metrics.get("macro_f1"),
                             metrics.get("weighted_f1"), metrics.get("test_samples")])
        return StreamingResponse(iter([output.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="roadsafe_report_{r.id[:8]}.csv"'})
    data = get_storage().get_bytes(r.file_path)
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="roadsafe_report_{r.id[:8]}.md"'},
    )
