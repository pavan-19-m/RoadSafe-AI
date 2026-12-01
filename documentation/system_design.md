# RoadSafe AI -- System Design Specification

## 1. System Boundaries and Scope

RoadSafe AI is a **research and decision-support prototype** for:
1. Classifying tabular road accident records into three severity levels (`Minor`, `Serious`, `Fatal`) using four comparative models: Logistic Regression, Histogram-based Gradient Boosting, Standalone Kolmogorov-Arnold Network (KAN), and Hybrid Attention-KAN-Autoencoder (HAKA).
2. Explaining tabular model predictions using SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`).
3. Classifying road surface hazard images (`Plain` vs `Pothole`) using a separate Convolutional Neural Network (CNN) with genuine Grad-CAM spatial attribution.

**Explicit Non-Claims:** RoadSafe AI does not prevent accidents, replace emergency services, provide real-time emergency dispatch, or guarantee individual real-world outcome accuracy.

## 2. Role-Based Access Control (RBAC) Matrix

| Capability | ADMIN | ANALYST | VIEWER |
| :--- | :---: | :---: | :---: |
| View Dashboard, Models, Evaluation, Reports | Yes | Yes | Yes |
| View Permitted Datasets & EDA | Yes | Yes | Yes |
| Run Predictions, SHAP, & Image Analysis | Yes | Yes | No |
| Upload Datasets & Trigger Training Jobs | Yes | Yes | No |
| Activate / Deactivate Model Versions | Yes | Yes | No |
| Generate Reports | Yes | Yes | No |
| User Administration, System Config, Audit Logs | Yes | No | No |

## 3. Storage Separation

- **Relational Metadata (PostgreSQL):** Users, refresh tokens, dataset metadata, dataset versions, training jobs, model registry records, prediction history, image analysis records, generated reports, and audit logs.
- **Object Storage (MinIO / S3 / Local Storage Adapter):** Raw uploaded CSVs, fitted preprocessing pipelines (`.joblib`), trained model weights (`.joblib`, `.pt`), SHAP explanation artifacts, uploaded road images, Grad-CAM heatmaps/overlays, and exported reports.

## 4. Authentication & Session Flow

```mermaid
sequenceDiagram
    participant U as User (React)
    participant A as FastAPI (/api/v1/auth)
    participant D as PostgreSQL

    U->>A: POST /auth/login (email, password)
    A->>D: Verify Argon2 password hash & is_active
    A-->>U: Set HttpOnly access_token + refresh_token cookies & return user + CSRF token
    U->>A: Protected Request (Cookie + X-CSRF-Token or Bearer JWT)
    A->>A: Validate JWT & RBAC role
    A-->>U: 200 OK / 401 / 403
```
