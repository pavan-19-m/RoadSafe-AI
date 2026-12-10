"""Versioned defaults for new experiments, stored with the existing audit history."""

from pydantic import BaseModel, Field
from typing import Literal

from ..core.config import get_settings
from ..db.models import AuditLog


class ExperimentSettings(BaseModel):
    epochs: int = Field(50, ge=2, le=100)
    batch_size: int = Field(64, ge=16, le=512)
    learning_rate: float = Field(0.001, ge=0.00001, le=0.1)
    random_seed: int = Field(42, ge=0, le=999999)
    imbalance: Literal["weighted", "unweighted"] = "weighted"
    early_stopping_patience: int = Field(10, ge=1, le=20)
    image_epochs: int = Field(30, ge=1, le=30)
    shap_chunk_size: int = Field(20, ge=1, le=100)
    shap_samples: int = Field(64, ge=32, le=256)
    max_training_jobs: int = Field(1, ge=1, le=2)


def current_experiment_settings(db):
    latest = db.query(AuditLog).filter_by(action="EXPERIMENT_SETTINGS").order_by(AuditLog.created_at.desc()).first()
    if latest:
        return latest.id, ExperimentSettings.model_validate(latest.details)
    return None, ExperimentSettings()
