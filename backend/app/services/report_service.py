"""Research evaluation report generator."""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session

from ..db.models import Dataset, ModelRecord, Report
from ..storage.factory import get_storage
from .audit_service import log_audit_event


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
            f"- Synthetic Flag: {dataset.is_synthetic}",
        ])
    else:
        lines.append("- No dataset registered.")

    lines.extend(["", "## Model Evaluation Metrics (Held-Out Test Set)", ""])
    lines.append("| Model | Version | Accuracy | Macro-F1 | Weighted-F1 | Macro-Precision | Macro-Recall |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    summary_models = []
    for m in models:
        met = m.metrics or {}
        lines.append(
            f"| {m.name} | v{m.version} | {met.get('accuracy', 'N/A')} | {met.get('macro_f1', 'N/A')} | "
            f"{met.get('weighted_f1', 'N/A')} | {met.get('macro_precision', 'N/A')} | {met.get('macro_recall', 'N/A')} |"
        )
        summary_models.append({
            "id": m.id,
            "name": m.name,
            "model_type": m.model_type,
            "version": m.version,
            "metrics": met,
        })

    lines.extend([
        "",
        "## Methodological Notes",
        "- All tabular models were evaluated on the exact same stratified held-out test split.",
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
