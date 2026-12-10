"""System health, readiness, and Prometheus metrics routes."""

import os
from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.orm import Session

from ...core.exceptions import NotFoundError
from ...core.metrics import render_metrics
from ...db.models import Dataset, DatasetVersion, ModelRecord
from ...db.session import get_db
from ...services.dataset_service import dataset_source_kind
from ...storage.factory import get_storage

router = APIRouter(tags=["System"])

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_RESEARCH_DOCS = {
    "literature_review": ("Literature Review", os.path.join(_REPO_ROOT, "research", "literature_review.md")),
    "research_gap": ("Research Gap & Novelty", os.path.join(_REPO_ROOT, "research", "research_gap.md")),
    "haka_justification": ("HAKA Justification", os.path.join(_REPO_ROOT, "research", "haka_research_justification.md")),
    "gradcam_research": ("Grad-CAM Methodology", os.path.join(_REPO_ROOT, "research", "gradcam_research.md")),
    "shap_research": ("SHAP Methodology", os.path.join(_REPO_ROOT, "research", "shap_research.md")),
    "bibliography": ("BibTeX Bibliography", os.path.join(_REPO_ROOT, "research", "bibliography.bib")),
    "model_diagnosis": ("Model Diagnosis & Improvement", os.path.join(_REPO_ROOT, "documentation", "model_diagnosis_report.md")),
    "upgrade_report": ("Upgrade Verification & Limitations", os.path.join(_REPO_ROOT, "documentation", "UPGRADE_REPORT.md")),
    "faculty_viva": ("Faculty Review Questions", os.path.join(_REPO_ROOT, "documentation", "faculty_review", "expected_questions.md")),
}


@router.get("/public/research-docs")
def list_public_research_docs():
    return {
        "documents": [
            {"id": doc_id, "title": title}
            for doc_id, (title, path) in _RESEARCH_DOCS.items()
            if os.path.isfile(path)
        ]
    }


@router.get("/public/research-docs/{doc_id}")
def get_public_research_doc(doc_id: str):
    entry = _RESEARCH_DOCS.get(doc_id)
    if not entry or not os.path.isfile(entry[1]):
        raise NotFoundError("Research document not found")
    with open(entry[1], "r", encoding="utf-8") as f:
        return {"id": doc_id, "title": entry[0], "content": f.read()}


@router.get("/public/benchmark")
def public_benchmark(db: Session = Depends(get_db)):
    rows = (
        db.query(ModelRecord)
        .filter(
            ModelRecord.status == "ACTIVE",
            ModelRecord.model_type.in_(["logistic_regression", "gradient_boosting", "standalone_kan", "haka"]),
        )
        .order_by(ModelRecord.version.desc(), ModelRecord.created_at.desc())
        .all()
    )
    latest_by_type = {}
    for r in rows:
        sources = r.configuration.get("datasets", [])
        source = db.get(DatasetVersion, r.dataset_version_id) if r.dataset_version_id else None
        dataset = db.get(Dataset, source.dataset_id) if source else None
        documented_real = (all(item.get("source_kind") == "real" for item in sources) if sources else
                           bool(dataset and dataset_source_kind(dataset) == "real"))
        if documented_real and r.model_type not in latest_by_type:
            latest_by_type[r.model_type] = {
                "name": r.name,
                "version": r.version,
                "accuracy": (r.metrics or {}).get("accuracy"),
                "macro_f1": (r.metrics or {}).get("macro_f1"),
                "weighted_f1": (r.metrics or {}).get("weighted_f1"),
                "comparison_id": (r.metrics or {}).get("comparison_id"),
            }
    return {"models": latest_by_type}


@router.get("/health")
def health():
    return {"status": "ok", "service": "roadsafe-ai"}


@router.get("/ready")
def ready(db: Session = Depends(get_db)):
    checks = {"database": "down", "storage": "down"}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:
        pass
    try:
        get_storage().exists("healthcheck_probe")
        checks["storage"] = "ok"
    except Exception:
        pass
    all_ok = all(v == "ok" for v in checks.values())
    return {"status": "ready" if all_ok else "degraded", "checks": checks}


@router.get("/metrics")
def metrics():
    payload, media_type = render_metrics()
    return Response(content=payload, media_type=media_type)
