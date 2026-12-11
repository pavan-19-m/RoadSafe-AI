"""Research evaluation report generator."""

import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session

from ..db.models import Dataset, DatasetVersion, ModelRecord, Report
from ..storage.factory import get_storage
from .audit_service import log_audit_event
from .dataset_service import dataset_source_kind


def generate_evaluation_report(
    db: Session,
    user_id: Optional[str],
    title: str,
    report_type: str = "evaluation_summary",
    dataset_id: Optional[str] = None,
) -> Report:
    models = (
        db.query(ModelRecord)
        .filter(ModelRecord.status == "ACTIVE")
        .order_by(ModelRecord.created_at.desc())
        .all()
    )
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first() if dataset_id else db.query(Dataset).order_by(Dataset.created_at.desc()).first()

    if dataset_id:
        version_ids = {row.id for row in db.query(DatasetVersion).filter_by(dataset_id=dataset_id).all()}
        models = [model for model in models if model.dataset_version_id in version_ids or
                  any(source.get("id") == dataset_id for source in model.configuration.get("datasets", []))]
    lines = [
        f"# {title}",
        "",
        f"Generated At: {datetime.now(timezone.utc).isoformat()}",
        f"Report Type: {report_type}",
        "",
        "## Dataset Summary",
    ]
    if dataset:
        lines.extend([
            f"- Name: {dataset.name}",
            f"- Source: {dataset.source or 'User Upload'}",
            f"- Rows: {dataset.row_count}",
            f"- Target Column: {dataset.target_column}",
            f"- SHA-256: `{dataset.file_hash}`",
            f"- Source Classification: {dataset_source_kind(dataset)}",
        ])
    else:
        lines.append("- No dataset registered.")

    lines.extend(["", "## Persisted Model Evaluation Metrics", ""])
    lines.append("| Model | Version | Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall | Comparison run |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

    summary_models = []
    for m in models:
        met = m.metrics or {}
        lines.append(
            f"| {m.name} | v{m.version} | {met.get('accuracy', 'N/A')} | {met.get('macro_f1', 'N/A')} | "
            f"{met.get('weighted_f1', 'N/A')} | {met.get('macro_precision', 'N/A')} | {met.get('macro_recall', 'N/A')} | "
            f"{met.get('comparison_id', 'Legacy or separate evaluation')} |"
        )
        summary_models.append({
            "id": m.id,
            "name": m.name,
            "model_type": m.model_type,
            "version": m.version,
            "metrics": met,
            "training_job_id": m.training_job_id,
            "dataset_version_id": m.dataset_version_id,
        })

    lines.extend([
        "",
        "## Methodological Notes",
        "- Compare tabular metrics within the same recorded comparison run and evaluation scope.",
        "- Preprocessing (imputation, scaling, one-hot encoding) was fit strictly on training data.",
        "- RoadSafe AI is a research and decision-support prototype and does not prove causal relationships.",
    ])

    md_bytes = "\n".join(lines).encode("utf-8")
    key = f"reports/{uuid.uuid4().hex[:12]}_report.md"
    get_storage().put_bytes(key, md_bytes, content_type="text/markdown")

    rep = Report(
        title=title,
        report_type=report_type,
        format="markdown",
        file_path=key,
        summary_data={"models": summary_models, "dataset_id": dataset.id if dataset else None},
        created_by=user_id,
    )
    db.add(rep)
    db.commit()
    db.refresh(rep)
    log_audit_event(db, "REPORT_GENERATE", "report", user_id=user_id, resource_id=rep.id)
    return rep
