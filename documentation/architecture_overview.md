# RoadSafe AI — System Architecture Overview

This document describes the **actual implemented architecture** of RoadSafe AI (`backend/app/`, `frontend/src/`).

---

## 1. System Architecture Diagram

```mermaid
flowchart TB
    User["User Browser (React 19 + TypeScript + Vite + Tailwind + Three.js)"]
    Proxy["Nginx Reverse Proxy (Docker) / Vite Dev Proxy / SPA Static Mount"]
    API["FastAPI Application (/api/v1)"]
    Security["Security Layer (Argon2, JWT, CSRF, RBAC, Rate Limiter, Upload Validator)"]
    Services["Service Layer (Dataset, Training, Model, Prediction, SHAP, Image, Report, Audit)"]
    ML["AI/ML & Vision Engine (Scikit-learn, PyTorch KAN/HAKA, SHAP, ResNet18, RoadHazardCNN, FasterRCNN-v2, Grad-CAM)"]
    Worker["Celery Worker (Optional Redis Broker / Thread Fallback)"]
    DB["SQLAlchemy 2.0 ORM (SQLite local / PostgreSQL production)"]
    Storage["Storage Adapter (Local ./storage_objects / S3-MinIO)"]

    User --> Proxy
    Proxy --> API
    API --> Security
    Security --> Services
    Services --> ML
    Services --> Worker
    Worker --> ML
    Services --> DB
    Worker --> DB
    Services --> Storage
    Worker --> Storage
```

---

## 2. Component Diagram

```mermaid
flowchart LR
    subgraph Frontend["frontend/src/"]
        Landing["LandingPage + Three.js Scenes"]
        AuthCtx["AuthProvider + ProtectedRoute"]
        Dash["Dashboard, Datasets, Analysis, Hotspots"]
        Predict["Prediction, Simulator, Batch Prediction, SHAP"]
        Vision["Images, Grad-CAM Studio Gallery, Experiments"]
        Admin["Reports, Research, Settings, Admin"]
    end

    subgraph Backend["backend/app/"]
        Routers["api/v1/* (11 Routers)"]
        Sec["security/* (auth, rbac, rate_limit, upload_security)"]
        Svc["services/* (9 Domain Services)"]
        MLEng["ml/* (13 ML/CV/XAI Modules)"]
        ORM["db/models.py (12 Tables)"]
    end

    Frontend -->|"REST JSON + FormData + Cookies/Bearer"| Routers
    Routers --> Sec
    Routers --> Svc
    Svc --> MLEng
    Svc --> ORM
```

---

## 3. Data Flow Diagram (Tabular & Vision Pipelines)

```mermaid
flowchart TD
    CSV["Tabular CSV Upload (rta_dataset_raw.csv)"] --> Val["Schema + Leakage Column Shield"]
    Val --> Split["Stratified 70/15/15 Train/Val/Test Split"]
    Split --> Prep["Fit Imputer/Scaler/OneHot on Train Only"]
    Prep --> Models["Train LR, HistGBM, Standalone KAN, HAKA"]
    Models --> Eval["Untouched Test Eval + Calibration + Ablation"]
    Eval --> SHAP["Predict + SHAP Values + 8-Section NL Report"]

    Img["Accident Image Upload (PNG/JPG/WEBP)"] --> ImgSec["Magic-Byte + Decompression Bomb Check"]
    ImgSec --> SceneCNN["AccidentSceneCNN (ResNet18) + layer4 Grad-CAM"]
    ImgSec --> HazardCNN["RoadHazardCNN (Plain vs Pothole) + conv4 Grad-CAM"]
    ImgSec --> Det["FasterRCNN-ResNet50-FPN-v2 (Vehicles & People)"]
    SceneCNN --> Report["Evidence-Tagged A-F Structured Report"]
    HazardCNN --> Report
    Det --> Report
```

---

## 4. Database Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ REFRESH_TOKENS : holds
    USERS ||--o{ PASSWORD_RESET_TOKENS : requests
    USERS ||--o{ DATASETS : owns
    USERS ||--o{ TRAINING_JOBS : starts
    USERS ||--o{ PREDICTIONS : runs
    USERS ||--o{ IMAGE_ANALYSES : uploads
    USERS ||--o{ BATCH_IMAGE_EXPERIMENTS : runs
    USERS ||--o{ REPORTS : generates
    USERS ||--o{ AUDIT_LOGS : records

    DATASETS ||--o{ DATASET_VERSIONS : versions
    DATASETS ||--o{ TRAINING_JOBS : feeds
    TRAINING_JOBS ||--o| MODELS : produces
    DATASET_VERSIONS ||--o{ MODELS : trains
    MODELS ||--o{ PREDICTIONS : serves
    MODELS ||--o{ IMAGE_ANALYSES : analyzes
    MODELS ||--o{ BATCH_IMAGE_EXPERIMENTS : evaluates
```

---

## 5. Deployment Diagram

```mermaid
flowchart LR
    subgraph Local["Local / Academic Turnkey Mode"]
        RunPy["python run.py (FastAPI + Static frontend/dist + SQLite + Local Storage)"]
    end

    subgraph Docker["Docker Compose Stack (docker-compose.yml)"]
        Nginx["nginx (:80)"] --> BackendC["backend (FastAPI :8000)"]
        BackendC --> PostgresC["postgres (:5432)"]
        BackendC --> RedisC["redis (:6379)"]
        BackendC --> MinioC["minio (:9000)"]
        CeleryC["celery-worker"] --> RedisC
        CeleryC --> PostgresC
        CeleryC --> MinioC
    end
```

---

## 6. Implemented API Surface (`/api/v1`)

| Prefix / Router | Key Endpoints | Auth / Role |
| :--- | :--- | :--- |
| `system.py` | `GET /health`, `GET /ready`, `GET /metrics`, `GET /public/benchmark`, `GET /public/research-docs` | Public |
| `auth.py` | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` | Public / Authenticated |
| `users.py` | `GET /users/me`, `PATCH /users/me`, `POST /users/me/password` | Authenticated |
| `datasets.py` | `GET /datasets`, `POST /datasets/upload`, `GET /datasets/{id}/eda`, `GET /datasets/{id}/hotspots` | Viewer+ / Analyst+ |
| `training.py` | `POST /training/jobs`, `GET /training/jobs`, `GET /training/jobs/{id}` | Analyst+ / Viewer+ |
| `models.py` | `GET /models`, `GET /models/comparison`, `GET /models/ablation`, `POST /models/{id}/activate` | Viewer+ / Analyst+ |
| `predictions.py` | `POST /predictions`, `POST /predictions/simulate`, `POST /predictions/batch`, `GET /predictions` | Analyst+ / Viewer+ |
| `explanations.py` | `POST /explanations/shap`, `GET /explanations/global/{model_id}` | Viewer+ / Analyst+ |
| `images.py` | `GET /images/models-info`, `POST /images/analyze`, `POST /images/batch-experiment`, `GET /images/{id}/report`, `GET /images/artifacts/{id}/{kind}` | Viewer+ / Analyst+ |
| `reports.py` | `POST /reports/generate`, `GET /reports`, `GET /reports/{id}/download?format=md|pdf` | Analyst+ / Viewer+ |
| `admin.py` | `GET /admin/users`, `PATCH /admin/users/{id}/role`, `GET /admin/audit-logs`, `GET /admin/system-stats` | `ADMIN` only |
