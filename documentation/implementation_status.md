# RoadSafe AI — Implementation Status Matrix

**Last Verified:** 2026-12-11
**Status Legend:** `Implemented and verified` | `Implemented but not verified` | `Partially implemented` | `Not implemented` | `Blocked`

---

| Feature / Module | Status | Evidence (Files & Tests) |
| :--- | :--- | :--- |
| **Tabular ML: Logistic Regression** | Implemented and verified | `backend/app/ml/tabular_models.py`; `tests/test_pipeline.py`, `tests/test_v2_backend.py` |
| **Tabular ML: HistGradientBoosting** | Implemented and verified | `backend/app/ml/tabular_models.py`; `tests/test_pipeline.py`, `tests/test_v2_backend.py` |
| **Tabular ML: Standalone KAN (B-splines)** | Implemented and verified | `backend/app/ml/kan.py`; `tests/test_pipeline.py::test_standalone_kan` |
| **Tabular ML: HAKA (AE + Attention + KAN)** | Implemented and verified | `backend/app/ml/haka.py`, `autoencoder.py`, `attention.py`; `test_haka_ablation_modes_and_evaluator_metrics` |
| **HAKA Ablation & Calibration Metrics** | Implemented and verified | `backend/app/ml/evaluator.py`, `saved_models/ablation_results.json`, `GET /api/v1/models/ablation` |
| **Leakage-Free Preprocessing & 70/15/15 Split** | Implemented and verified | `backend/app/ml/preprocessing.py`; `test_target_leakage_shield`, `test_preprocessing_leakage_and_models` |
| **SHAP Natural-Language Explanations (A–H)** | Implemented and verified | `backend/app/ml/shap_explainer.py`, `backend/app/services/shap_reasoning_service.py`; `test_shap_human_readable_reasoning_report` |
| **RoadHazardCNN (Plain vs Pothole)** | Implemented and verified | `backend/app/ml/image_cnn.py`; `tests/test_pipeline.py::test_cnn_forward_pass` |
| **AccidentSceneCNN (ResNet18)** | Implemented and verified | `backend/app/ml/accident_cnn.py`; `test_image_structured_report_and_20plus_batch_experiment` |
| **Vehicle & Person Detection (FasterRCNN-ResNet50-FPN-v2)** | Implemented and verified | `backend/app/ml/object_detector.py`; `backend/app/api/v1/images.py` |
| **Genuine Hook-Based Grad-CAM** | Implemented and verified | `backend/app/ml/gradcam.py`; `test_gradcam_real_heatmap`, `test_gradcam_rgba_and_grayscale_handling` |
| **Evidence-Tagged Structured Image Report (A–F)** | Implemented and verified | `backend/app/services/structured_report_service.py`; `test_image_structured_report_and_20plus_batch_experiment` |
| **20+ Image Experiment & Grad-CAM Studio Gallery** | Implemented and verified | `backend/app/services/image_service.py`, `frontend/src/pages/GalleryPage.tsx`, `ExperimentsPage.tsx` |
| **Helmet, Seatbelt, Debris & Part-Damage Detection** | Not implemented (Blocked by missing labeled datasets) | Explicitly reported as `UNSUPPORTED` / `UNKNOWN` in `images.py` and `structured_report_service.py` |
| **What-If Simulator & Batch CSV Prediction** | Implemented and verified | `frontend/src/pages/SimulatorPage.tsx`, `BatchPredictionPage.tsx`, `backend/app/api/v1/predictions.py` |
| **Hotspot Analytics & Dataset Quality EDA** | Implemented and verified | `frontend/src/pages/HotspotsPage.tsx`, `DatasetsPage.tsx`, `backend/app/api/v1/datasets.py` |
| **Markdown & PDF Report Generation** | Implemented and verified | `backend/app/services/report_service.py`, `backend/app/api/v1/reports.py`; `test_pdf_report_hotspots_ablation_and_batch_predict` |
| **Auth, RBAC, CSRF, Rate Limit & Upload Security** | Implemented and verified | `backend/app/security/*.py`; `test_auth_and_rbac`, `test_upload_security_rejects_malicious` |
| **Database Schema (SQLAlchemy 2.0 + Alembic)** | Implemented and verified | `backend/app/db/models.py`, `backend/alembic/` |
| **3D Landing Page + Unified Dashboard UI** | Implemented and verified | `frontend/src/pages/LandingPage.tsx`, `frontend/src/App.tsx`; `npm run build`, `vitest` |
| **Docker, Docker Compose, Nginx & GitHub CI** | Implemented but not verified in live container runtime | `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `nginx/`, `.github/workflows/ci.yml` |
