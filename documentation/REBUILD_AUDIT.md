# RoadSafe AI -- Repository Rebuild Audit

**Audit Date:** 2026-11-28  
**Scope:** Full inspection of existing repository structure, Git history, datasets, ML/DL models, API endpoints, frontend assets, dependencies, security posture, and documentation prior to ground-up rebuild.

---

## 1. Existing Project Structure

- `backend/` -- Flat module layout (`main.py`, `database.py`, `data_processing.py`, `training.py`, `evaluation.py`, `explainability.py`, `gradcam.py`, `image_processing.py`, `location_analysis.py`, `models/{autoencoder,attention,kan,haka,tabular_models,image_cnn}.py`).
- `frontend/` -- `package.json` (React 19 + Vite 6 + Lucide), `src/App.jsx`, `src/main.jsx`, `src/components/Sidebar.jsx`, and a standalone hand-written `frontend/dist/index.html`.
- `data/` -- `indian_roads_dataset.csv` (20,000 rows), `images/train/{Plain,Pothole}` (112 images), `roadsafe.db` (SQLite).
- `saved_models/` -- `logistic_regression.joblib`, `gradient_boosting.joblib`, `standalone_kan.pt`, `haka_model.pt`, `road_hazard_cnn.pt`, `preprocessor.joblib`, `latest_metrics.json`.
- `tests/` -- `test_pipeline.py` (15 unit tests).
- Root files -- `run.py`, `train_all.py`, `README.md`, `AUDIT_REPORT.md`, `FACULTY_REVIEW_PREPARATION.md`, `REVIEW_1_RUBRIC_DOCUMENTATION.md`, `SYSTEM_ARCHITECTURE_DIAGRAMS.md`.

---

## 2. Files Worth Preserving (After Refactoring/Verification)

1. `backend/models/kan.py` -- Genuine Cox-de Boor B-spline implementation (`b_splines`, `KANLinear`, `StandaloneKAN`). Needs integration into the new modular ML package with configurable hyperparameters and clean serialization.
2. `backend/models/autoencoder.py` and `backend/models/haka.py` -- Genuine Autoencoder + Attention + KAN hybrid architecture (`HAKAModel`) with joint classification + reconstruction loss.
3. `backend/gradcam.py` -- Genuine hook-based `GradCAM` computing spatial activation maps from `conv4` gradients.
4. `data/images/train/{Plain,Pothole}` -- 112 real road surface images (60 Plain, 52 Pothole) suitable for a separate road-hazard CNN task once split properly into Train/Val/Test.

---

## 3. Broken Files and Bugs Identified

1. **Frontend React App (`frontend/src/`) Cannot Build:** `App.jsx` imports 5 view components (`DashboardView`, `ModelComparisonView`, `SeverityPredictionView`, `RoadHazardView`, `AcademicReviewView`) that do not exist on disk. `frontend/node_modules/` is absent.
2. **`frontend/dist/index.html` Integration Bugs:**
   - Reads `stats.severity_distribution.Minor` on an array or mismatched object, falling back to hardcoded numbers.
   - Reads `preview.records` instead of `preview.preview_records`, leaving the data preview table stuck loading.
   - Hardcodes sample image dropdown labels (`sample_id=0` labeled as Pothole when `Plain` is loaded first).
   - Hardcodes 4-model evaluation metrics that do not match `saved_models/latest_metrics.json`.
   - Displays raw LaTeX delimiters without KaTeX rendering.
   - Contains emojis in UI and documentation headings.
3. **`run.py` Retraining Crash:** Line 81 calls `train_all_tabular_models(epochs=12, batch_size=128)` without the required `df` argument, raising `TypeError`.
4. **SHAP Explainability Bugs (`backend/explainability.py`, `backend/main.py`):**
   - `TreeExplainer` branch checks `"gradient_boosting"` (with underscore), whereas `main.py` passes `"Gradient Boosting"` (with space), so `TreeExplainer` never executes.
   - `LinearExplainer` is documented but not implemented.
   - `explain_instance()` uses single-feature zero-perturbation instead of SHAP because `RoadSafeXAI` is instantiated without `background_data`.

---

## 4. Unverified Datasets and Model Results

1. **`data/indian_roads_dataset.csv`:** No verifiable source URL, publisher, or license. Empirical checks show uniform ~2,500 rows across 8 cities, identical severity proportions (~55% minor / ~30% major / ~15% fatal) across weather and road types, and near-zero feature-target mutual information (`max MI = 0.0106`). `run.py` also falls back to `generate_synthetic_dataset()` while printing `"Saved authentic dataset"`. This file cannot be used as authentic research data.
2. **Test Set Leakage in Training (`backend/training.py`):** `X_test, y_test` is passed directly as `val_ds` inside the HAKA training loop, violating strict Train/Validation/Test separation.
3. **CNN Validation-Only Evaluation:** `RoadHazardCNN` trains on 89 images and evaluates on 23 validation images with no held-out test set, and saves the final epoch rather than the best validation checkpoint.
4. **Hardcoded Prevention Insights (`backend/main.py`):** `/api/xai/prevention-insights` returns fabricated static multipliers (`"2.8x"`, `"3.1x"`, `"42%"`) not derived from data.

---

## 5. Security Risks

1. **No Authentication or Authorization:** All endpoints are completely open; no user accounts, password hashing, JWT/cookie sessions, or RBAC exist.
2. **Permissive CORS:** `allow_origins=["*"]` with `allow_credentials=True`.
3. **Unsecured File Uploads:** No magic-byte/MIME validation, no image dimension/decompression bomb limits, no size quotas, and no object storage isolation.
4. **No Rate Limiting or Audit Logging:** Expensive endpoints (training, SHAP, Grad-CAM, uploads) have no rate limits or concurrency caps.
5. **SQLite-Only Persistence:** No PostgreSQL/SQLAlchemy/Alembic schema, no user/dataset/model-registry/job/audit tables.

---

## 6. Architectural Issues Requiring Replacement

1. **Flat Monolithic Files:** Business logic, SQLite queries, ML inference, and HTTP routing are mixed inside `backend/main.py`.
2. **No Background Task Queue:** Training runs inside FastAPI `BackgroundTasks` in-process without Celery/Redis job state, logs, or cancellation.
3. **No Object Storage Abstraction:** Artifacts and uploads are written directly to local paths without S3/MinIO abstraction or integrity hashing.
4. **No Infrastructure/DevOps:** Missing Dockerfiles, `docker-compose.yml`, Nginx reverse proxy, `.env.example`, Alembic migrations, Prometheus metrics, and GitHub Actions CI.

---

## 7. Rebuild Plan Summary

The system will be rebuilt cleanly into a modular monolith with:
- **Authentic Dataset:** Replace the unverified synthetic tabular CSV with the verified public Addis Ababa Road Traffic Accident (`RTA Dataset`, 12,316 records, 32 columns, real severity labels) with full provenance and strict leakage exclusion, plus proper 70/15/15 Train/Val/Test splitting for both tabular and image pipelines.
- **Modular Backend (`backend/app/`):** FastAPI `/api/v1` REST API, SQLAlchemy 2.0 + Alembic (PostgreSQL primary with SQLite fallback for local/CI without Docker), Argon2 password hashing, JWT + HttpOnly cookie/Bearer auth with RBAC (`ADMIN`, `ANALYST`, `VIEWER`), Redis-backed rate limiting & caching (with in-memory fallback), Celery worker tasks (with synchronous/thread fallback when Redis is absent), and S3/MinIO + local object storage abstraction.
- **Verified ML/XAI:** Logistic Regression, HistGradientBoostingClassifier, Standalone KAN, and HAKA (Autoencoder + Attention + KAN) evaluated on untouched test data; genuine SHAP (`LinearExplainer` / `TreeExplainer` / `KernelExplainer`); ResNet18 transfer-learning / CNN for road hazards with genuine `GradCAM`.
- **Professional Frontend (`frontend/`):** React + TypeScript + Vite + Tailwind CSS + Recharts + Lucide icons, implementing all required routes, role-based navigation, dataset upload/EDA, training jobs, model registry/evaluation, prediction + SHAP, image classification + Grad-CAM, reports, and admin panels -- with zero emojis and zero hardcoded fake metrics.
