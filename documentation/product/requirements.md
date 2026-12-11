# RoadSafe AI — Functional & Non-Functional Requirements

## 1. Functional Requirements (FR)

| ID | Description | Priority | Stakeholder | Dependencies | Acceptance Criteria | Testing Method | Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **FR-01** | Authenticate users with Argon2 password hashing, JWT access/refresh tokens, CSRF protection, and RBAC (`ADMIN`, `ANALYST`, `VIEWER`). | P0 | All Users | `auth.py`, `rbac.py` | Unauthenticated/unauthorized requests return 401/403; role boundaries enforced. | `test_auth_and_rbac` | Implemented and verified |
| **FR-02** | Upload, validate, hash (SHA-256), and profile CSV datasets with leakage-column detection and quality EDA. | P0 | Analyst, Researcher | `datasets.py`, `dataset_service.py` | Malicious/oversized uploads rejected; EDA returns missingness, class balance, and schema. | `test_upload_security_rejects_malicious`, `test_end_to_end_api_dataset_eda_and_report` | Implemented and verified |
| **FR-03** | Train and evaluate 4 tabular models (Logistic Regression, HistGradientBoosting, Standalone KAN, HAKA) on stratified 70/15/15 splits without Random Forest. | P0 | Researcher | `trainer.py`, `preprocessing.py`, `evaluator.py` | Preprocessor fit only on train; metrics include Accuracy, Balanced Acc, Macro/Weighted F1, Brier, ECE, and majority baseline. | `test_preprocessing_leakage_and_models`, `test_haka_ablation_modes_and_evaluator_metrics` | Implemented and verified |
| **FR-04** | Predict accident severity (`Minor`, `Serious`, `Fatal`) for single records, What-If counterfactuals, and CSV batches. | P0 | Analyst | `predictions.py`, `model_service.py` | Returns class, probabilities, and persists prediction record; batch handles CSV rows efficiently. | `test_tabular_prediction_all_four_models`, `test_pdf_report_hotspots_ablation_and_batch_predict` | Implemented and verified |
| **FR-05** | Generate class-specific SHAP values and 8-section natural-language explanations grouped into Driver, Road, Environmental, Vehicle, and Safety factors. | P0 | Analyst, Reviewer | `shap_explainer.py`, `shap_reasoning_service.py` | Distinguishes increasing vs decreasing SHAP contributions; never fabricates unobserved causes or safety gear. | `test_shap_human_readable_reasoning_report` | Implemented and verified |
| **FR-06** | Separate `RoadHazardCNN` (`Plain` vs `Pothole`), `AccidentSceneCNN` (ResNet18 `Accident` vs `Non_Accident`), and `FasterRCNN-ResNet50-FPN-v2` object detection. | P0 | Analyst, Researcher | `image_cnn.py`, `accident_cnn.py`, `object_detector.py` | Each model reports its true scope; unsupported tasks (helmet, seatbelt, debris) marked `UNSUPPORTED`. | `test_image_structured_report_and_20plus_batch_experiment` | Implemented and verified |
| **FR-07** | Compute genuine hook-based Grad-CAM heatmaps and overlays, supporting RGB/RGBA/Grayscale inputs and saving artifacts. | P0 | Analyst, Researcher | `gradcam.py`, `image_service.py` | Returns original, heatmap, overlay, predicted class, model confidence, and target layer (`conv4`/`layer4`). | `test_gradcam_real_heatmap`, `test_gradcam_rgba_and_grayscale_handling` | Implemented and verified |
| **FR-08** | Generate evidence-tagged (A–F) structured image analysis reports using `OBSERVED`, `MODEL DETECTED`, `POSSIBLE`, `UNKNOWN`. | P0 | Analyst, Reviewer | `structured_report_service.py` | Report never invents hidden injuries, speed, or driver negligence. | `test_image_structured_report_and_20plus_batch_experiment` | Implemented and verified |
| **FR-09** | Execute 20+ unique image batch experiments and browse results in Grad-CAM Studio gallery with search, filters, pagination, and opacity/zoom controls. | P0 | Researcher, Reviewer | `images.py`, `GalleryPage.tsx` | All 20+ unique images persisted with ground-truth comparison where labeled. | `test_image_structured_report_and_20plus_batch_experiment` | Implemented and verified |
| **FR-10** | Generate and download Markdown and PDF evaluation reports and view geographic/area hotspot analytics. | P1 | Analyst, Reviewer | `reports.py`, `HotspotsPage.tsx` | Valid `.md` and `.pdf` files downloaded; hotspot risk stats computed from dataset. | `test_pdf_report_hotspots_ablation_and_batch_predict` | Implemented and verified |

---

## 2. Non-Functional Requirements (NFR)

| Category | Requirement | Target / Mechanism | Verification |
| :--- | :--- | :--- | :--- |
| **Performance** | Tabular inference < 200ms; vectorized batch CSV prediction; code-split frontend bundle. | Main JS chunk `269.04 kB` via `React.lazy`; single-pass batch inference. | Verified in `vite build` & `test_v2_backend.py` |
| **Reliability** | Graceful fallback when Redis/Celery or WebGL is unavailable; DB session isolation. | Thread fallback for training; CSS/SVG fallback for 3D scenes. | Verified in `App.test.tsx` & `test_v2_backend.py` |
| **Security** | Argon2 hashing, HttpOnly JWT + CSRF, RBAC, magic-byte & pixel-bomb checks, security headers. | `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`. | Verified in `test_auth_and_rbac`, `test_upload_security_rejects_malicious` |
| **Availability** | Liveness (`/api/v1/health`) and readiness (`/api/v1/ready`) probes. | Checks DB `SELECT 1` and storage availability. | Verified in `test_health_and_ready` |
| **Scalability** | Stateless API + optional Celery/Redis worker + S3/MinIO object storage adapter. | Configurable via `.env` without code rewrites. | Verified in `config.py` & `docker-compose.yml` |
| **Maintainability** | Modular `api/services/ml/db/security/storage` separation; TypeScript strict mode. | `tsc -b` 0 errors; modular Python packages. | Verified in `npm run build` |
| **Usability** | Unified `#101820`/`#172633`/`#E04F45` palette, clear error/loading states, natural-language XAI. | Shared `UiPrimitives.tsx` and `Layout.tsx`. | Verified across all pages |
| **Accessibility** | Semantic HTML, ARIA labels, keyboard navigation, `prefers-reduced-motion` support in 3D scenes. | `HeroSection.tsx` & `UiPrimitives.tsx`. | Verified in `App.test.tsx` |
| **Compatibility** | Modern desktop/mobile browsers; Python 3.12; Windows & Linux CI. | `ci.yml` targets Ubuntu + Python 3.12 + Node 22. | Verified locally on Windows |
| **Privacy** | No personal PII required; no secrets in frontend or Git; sanitized filenames. | UUID-based storage keys; `.gitignore` blocks `.env` and `*.db`. | Verified in `upload_security.py` & `.gitignore` |
| **Data Integrity** | SHA-256 dataset hashing, strict leakage-column exclusion, FK constraints & unique version keys. | `DatasetVersion` & `ModelRecord` unique constraints. | Verified in `db/models.py` |
| **Recovery** | Automated DB schema creation + Alembic migrations + `run.py --seed` bootstrap. | Reproducible seeding with `random_seed=42`. | Verified in `test_v2_backend.py` |
| **Observability** | Structured JSON logging with `X-Request-ID` correlation + Prometheus `/api/v1/metrics`. | `HTTP_REQUESTS_TOTAL`, `HTTP_REQUEST_DURATION`. | Verified in `main.py` & `metrics.py` |
