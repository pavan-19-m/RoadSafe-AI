"""Report generation & download routes (/api/v1/reports)."""

import csv
import io
import textwrap
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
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


def _render_markdown_to_pdf(title: str, markdown_text: str) -> bytes:
    buf = io.BytesIO()
    lines: list[str] = []
    for raw_line in markdown_text.splitlines():
        clean = raw_line.strip()
        if not clean:
            lines.append("")
            continue
        wrapped = textwrap.wrap(clean, width=92) or [clean]
        lines.extend(wrapped)

    lines_per_page = 48
    pages = [lines[i:i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)]

    with PdfPages(buf) as pdf:
        for page_idx, chunk in enumerate(pages, start=1):
            fig = Figure(figsize=(8.27, 11.69), dpi=150)
            fig.patch.set_facecolor("#FFFFFF")
            ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
            ax.axis("off")
            ax.text(0.0, 0.985, f"RoadSafe AI 2.0 — {title}", fontsize=11, fontweight="bold", color="#101820", va="top")
            ax.plot([0, 1], [0.968, 0.968], color="#E04F45", linewidth=1.5, transform=ax.transAxes)
            y = 0.945
            for ln in chunk:
                is_heading = ln.startswith("#")
                ax.text(
                    0.0,
                    y,
                    ln.lstrip("# ") if is_heading else ln,
                    fontsize=9.5 if is_heading else 8.2,
                    fontweight="bold" if is_heading else "normal",
                    fontfamily="monospace" if "|" in ln else "sans-serif",
                    color="#101820" if is_heading else "#1E293B",
                    va="top",
                )
                y -= 0.019
            ax.text(0.98, 0.01, f"Page {page_idx}/{len(pages)}", fontsize=7.5, color="#64748B", ha="right")
            pdf.savefig(fig)
    return buf.getvalue()


@router.get("/{report_id}/download")
def download_report(
    report_id: str,
    format: str = Query(default="md", pattern="^(md|pdf)$"),
    output_format: str = Query(default="markdown", pattern="^(markdown|csv|pdf)$"),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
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
    if format == "pdf" or output_format == "pdf":
        pdf_bytes = _render_markdown_to_pdf(r.title, data.decode("utf-8", errors="replace"))
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="roadsafe_report_{r.id[:8]}.pdf"'},
        )
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="roadsafe_report_{r.id[:8]}.md"'},
    )
