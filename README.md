# RoadSafe AI -- Intelligent Road Accident Severity Prediction and Visual Analysis System

**Research Title:** Road Accident Severity Prediction Using a Hybrid Attention-KAN-Autoencoder (HAKA) Model  
**Disclaimer:** RoadSafe AI is an academic research and decision-support prototype. It does not prevent accidents, replace emergency services, or guarantee real-world outcome accuracy.

---

## Architecture Overview

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, React Router, TanStack Query, Recharts, Lucide Icons (`frontend/`)
- **Backend API:** FastAPI `/api/v1`, SQLAlchemy 2.0 ORM, Alembic migrations, Argon2 + JWT + CSRF RBAC, Redis rate limiting, Prometheus metrics (`backend/app/`)
- **Background Worker:** Celery + Redis (`backend/app/tasks/`)
- **Object Storage:** S3/MinIO + Local storage adapter (`backend/app/storage/`)
- **Tabular ML:** Logistic Regression, HistGradientBoostingClassifier, Standalone KAN (Cox-de Boor B-splines), Proposed HAKA (`backend/app/ml/`)
- **Explainability & Vision:** SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`) + `RoadHazardCNN` with genuine `GradCAM` on `conv4`

---

## Verified Benchmark Results (Held-Out Test Set, N = 1,848)

Dataset: Addis Ababa Road Traffic Accident Dataset (`data/rta_dataset_raw.csv`, 12,316 records, stratified 70/15/15 split).

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| Gradient Boosting (HistGBM) | 0.6310 | 0.3849 | 0.6878 |
| Standalone KAN | 0.8306 | 0.3616 | 0.7920 |
| Proposed HAKA | 0.8247 | 0.3556 | 0.7823 |
| Logistic Regression | 0.4886 | 0.3172 | 0.5822 |

Road Hazard Image CNN (`Plain` vs `Pothole`, 112 images, 70/15/15 split, N_test = 17):
- Test Accuracy: **0.8824 (88.24%)**, Macro-F1: **0.8786**.

---

## Quickstart

```bash
# 1. Install backend dependencies
pip install -r requirements.txt

# 2. Build React frontend
cd frontend && npm ci && npm run build && cd ..

# 3. Bootstrap DB, ingest dataset, and train all models
python -m backend.seed_and_train

# 4. Run application
python run.py
```

Open `http://127.0.0.1:8000` (API docs at `http://127.0.0.1:8000/docs`).

## Documentation Index
- [Rebuild Audit](documentation/REBUILD_AUDIT.md)
- [Architecture](documentation/architecture.md)
- [System Design](documentation/system_design.md)
- [Dataset Documentation](documentation/dataset_documentation.md)
- [Model Evaluation](documentation/model_evaluation.md)
- [Security](documentation/security.md)
- [Deployment](documentation/deployment.md)
