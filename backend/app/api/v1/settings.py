"""Administrator experiment defaults."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ...db.models import User
from ...db.session import get_db
from ...security.rbac import Role, require_roles
from ...services.audit_service import log_audit_event
from ...services.experiment_settings import ExperimentSettings, current_experiment_settings

router = APIRouter(prefix="/settings", tags=["Settings"])


@router.get("/experiments")
def get_experiment_settings(db: Session = Depends(get_db), _: User = Depends(require_roles(Role.ADMIN))):
    version, config = current_experiment_settings(db)
    return {"version": version, "settings": config}


@router.put("/experiments")
def save_experiment_settings(payload: ExperimentSettings, db: Session = Depends(get_db),
                             user: User = Depends(require_roles(Role.ADMIN))):
    record = log_audit_event(db, "EXPERIMENT_SETTINGS", "settings", user_id=user.id, details=payload.model_dump())
    return {"version": record.id, "settings": payload}
