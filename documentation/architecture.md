# RoadSafe AI -- System Architecture

## 1. Architectural Pattern: Modular Monolith with Background Workers

RoadSafe AI is structured as a **modular monolith** with a decoupled **Celery/Redis background worker** for compute-intensive ML/DL workloads (tabular model training, CNN training, SHAP attribution, batch predictions, and report generation). This avoids unnecessary microservices overhead while preserving strict separation of concerns across layers.

```mermaid
flowchart TB
    Client["Browser (React + TypeScript + Vite)"]
    Proxy["Nginx Reverse Proxy"]
    API["FastAPI Application (/api/v1)"]
    Auth["Auth & RBAC Middleware (Argon2 + JWT)"]
    Services["Application Service Layer"]
    ML["ML & XAI Layer (PyTorch, Scikit-learn, SHAP, Grad-CAM)"]
    Worker["Celery Background Worker"]
    PG["PostgreSQL (Metadata, Users, Jobs, Registry, Audit)"]
    Redis["Redis (Broker, Rate Limiting, Cache)"]
    Obj["Object Storage (MinIO / S3 / Local Adapter)"]

    Client --> Proxy
    Proxy --> API
    API --> Auth
    Auth --> Services
    Services --> PG
    Services --> Redis
    Services --> Obj
    Services --> Worker
    Worker --> Redis
    Worker --> PG
    Worker --> Obj
    Worker --> ML
    Services --> ML
```

## 2. Logical Layers

1. **Presentation Layer (`frontend/`):** React 19, TypeScript, Vite, Tailwind CSS, React Router, TanStack Query, React Hook Form, Zod, Recharts, Lucide Icons.
2. **API Layer (`backend/app/api/v1/`):** Versioned FastAPI routers (`/auth`, `/users`, `/datasets`, `/training`, `/models`, `/predictions`, `/explanations`, `/images`, `/reports`, `/admin`, `/health`, `/metrics`).
3. **Security & Middleware (`backend/app/core/`, `backend/app/security/`):** Argon2 password hashing, JWT access/refresh tokens with HttpOnly cookies + Bearer support, CSRF protection for cookie sessions, Redis-backed rate limiting, structured JSON logging, Prometheus instrumentation.
4. **Application/Service Layer (`backend/app/services/`):** Dataset validation & EDA, preprocessing orchestration, training job dispatch, model registry management, inference & SHAP explainability, image analysis & Grad-CAM, report generation, audit logging.
5. **ML Layer (`backend/app/ml/`):**
   - Tabular: Logistic Regression, HistGradientBoostingClassifier, Standalone KAN (Cox-de Boor B-splines), HAKA (Autoencoder + Latent Attention + KAN).
   - Computer Vision: Road Hazard CNN (ResNet18 transfer learning / ConvNet) + genuine hook-based Grad-CAM.
   - Explainability: SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`).
6. **Data & Storage Layer (`backend/app/db/`, `backend/app/storage/`):** SQLAlchemy 2.0 ORM, Alembic migrations, PostgreSQL (with SQLite fallback for local/CI without Docker), and an S3/MinIO + local filesystem storage abstraction.
7. **Background Task Layer (`backend/app/tasks/`):** Celery worker tasks for asynchronous training, evaluation, and batch processing, with an in-process thread fallback when Redis is unavailable.

## 3. Database Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ DATASETS : owns
    USERS ||--o{ TRAINING_JOBS : creates
    USERS ||--o{ PREDICTIONS : requests
    USERS ||--o{ IMAGE_ANALYSES : uploads
    USERS ||--o{ AUDIT_LOGS : triggers
    USERS ||--o{ REPORTS : generates

    DATASETS ||--o{ DATASET_VERSIONS : has
    DATASETS ||--o{ TRAINING_JOBS : trains_on
    DATASET_VERSIONS ||--o{ MODELS : produces

    TRAINING_JOBS ||--o| MODELS : registers
    MODELS ||--o{ PREDICTIONS : serves
    MODELS ||--o{ IMAGE_ANALYSES : classifies
```

## 4. End-to-End Data Flow

```mermaid
flowchart LR
    Upload["CSV Upload + Validation"] --> Hash["SHA-256 Hash + Storage"]
    Hash --> Split["Stratified 70/15/15 Split"]
    Split --> Prep["Fit Preprocessor on Train Only"]
    Prep --> Train["Background Worker: LR / HistGBM / KAN / HAKA"]
    Train --> Eval["Untouched Test Set Evaluation (Macro-F1, Acc, CM)"]
    Eval --> Reg["Model Registry (Versioned Artifact)"]
    Reg --> Pred["Real-Time Prediction + SHAP"]
```
