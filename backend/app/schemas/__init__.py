"""Pydantic schemas for authentication, users, datasets, training, models, predictions, images, reports."""

from datetime import datetime
from typing import Literal, Any, Dict, List, Optional
from pydantic import BaseModel, EmailStr, Field


class UserOut(BaseModel):
    id: str
    email: EmailStr
    full_name: str
    role: str
    is_active: bool
    created_at: datetime
    last_login: Optional[datetime] = None

    model_config = {"from_attributes": True}


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    csrf_token: str
    user: UserOut


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=10)
    new_password: str = Field(min_length=8, max_length=128)


class UserCreateRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(pattern="^(ADMIN|ANALYST|VIEWER)$")


class UserUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    role: Optional[str] = Field(default=None, pattern="^(ADMIN|ANALYST|VIEWER)$")
    is_active: Optional[bool] = None


class DatasetOut(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    license: Optional[str] = None
    file_hash: str
    file_size: int
    row_count: int
    column_count: int
    column_schema: Dict[str, Any]
    target_column: str
    selected_features: List[str]
    quality_summary: Dict[str, Any]
    is_synthetic: bool
    status: str
    owner_id: str
    created_at: datetime

    model_config = {"from_attributes": True}


class TrainingStartRequest(BaseModel):
    dataset_id: str
    external_dataset_id: str | None = None
    tune_learning_rate: bool = False
    additional_dataset_ids: List[str] = Field(default_factory=list)
    features: List[str] = Field(default_factory=list, max_length=60)
    imbalance: Literal["weighted", "unweighted", "focal", "balanced_sampling"] = "weighted"
    model_types: List[Literal["haka", "standalone_kan", "gradient_boosting", "logistic_regression",
                              "majority", "random_forest", "haka_no_autoencoder", "haka_no_attention",
                              "haka_no_kan"]] = Field(default=["haka"], min_length=1, max_length=9)
    epochs: int = Field(default=50, ge=2, le=100)
    batch_size: int = Field(default=64, ge=16, le=512)
    learning_rate: float = Field(default=0.001, ge=1e-5, le=0.1)
    latent_dim: int = Field(default=16, ge=4, le=128)
    kan_hidden_dim: int = Field(default=16, ge=4, le=128)
    grid_size: int = Field(default=5, ge=3, le=16)
    reconstruction_weight: float = Field(default=0.15, ge=0.0, le=2.0)
    early_stopping_patience: int = Field(default=10, ge=1, le=20)
    random_seed: int = Field(default=42, ge=0, le=999999)


class TrainingJobOut(BaseModel):
    id: str
    dataset_id: Optional[str] = None
    model_type: str
    configuration: Dict[str, Any]
    status: str
    progress: float
    logs: List[str]
    epoch_history: List[Dict[str, Any]]
    error_message: Optional[str] = None
    created_by: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ModelRecordOut(BaseModel):
    id: str
    name: str
    model_type: str
    architecture: str
    version: int
    dataset_version_id: Optional[str] = None
    training_job_id: Optional[str] = None
    feature_names: List[str]
    configuration: Dict[str, Any]
    metrics: Dict[str, Any]
    random_seed: int
    training_duration_sec: Optional[float] = None
    notes: Optional[str] = None
    status: str
    created_at: datetime

    model_config = {"from_attributes": True}


class PredictionRequest(BaseModel):
    model_id: Optional[str] = None
    model_type: Optional[str] = "haka"
    features: Dict[str, Any]
    include_shap: bool = True


class ShapRequest(BaseModel):
    model_id: Optional[str] = None
    model_type: str = "haka"
    features: Optional[Dict[str, Any]] = None
    target_class: Optional[int] = Field(default=None, ge=0, le=2)


class ReportCreateRequest(BaseModel):
    title: str = Field(default="RoadSafe AI Research Evaluation Report", min_length=3, max_length=255)
    report_type: str = Field(default="evaluation_summary")
    dataset_id: Optional[str] = None
