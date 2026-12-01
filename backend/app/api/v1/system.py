"""System health, readiness, and Prometheus metrics routes."""

from fastapi import APIRouter, Depends, Response
from sqlalchemy import text
from sqlalchemy.orm import Session

from ...core.metrics import render_metrics
from ...db.session import get_db
from ...storage.factory import get_storage

router = APIRouter(tags=["System"])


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
