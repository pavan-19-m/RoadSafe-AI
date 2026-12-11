# RoadSafe AI — Project Audit

**Audit Date:** 2026-12-11
**Branch:** `feature/road-safe-professional-upgrade`
**Repository:** `https://github.com/pavan-19-m/RoadSafe-AI`

---

## 1. Executive Audit Summary

RoadSafe AI has undergone a ground-up modular rebuild (`backend/app/`, `frontend/src/`) alongside legacy v1 compatibility modules (`backend/main.py`, `backend/models/`). The platform implements tabular accident severity prediction (`Minor`, `Serious`, `Fatal`) across four required models (Logistic Regression, HistGradientBoostingClassifier, Standalone KAN, and HAKA), genuine SHAP natural-language explainability, separated Computer Vision pipelines (`AccidentSceneCNN` ResNet18, `RoadHazardCNN` Plain vs Pothole, and `FasterRCNN-ResNet50-FPN-v2` object detection), genuine hook-based Grad-CAM, evidence-tagged A–F structured reports, a 20+ image batch experiment and Grad-CAM Studio gallery, and a unified `#101820` / `#172633` / `#E04F45` 3D landing page and dashboard.

### Baseline Verification Results (Observed)

| Check | Command | Result | Notes |
| :--- | :--- | :--- | :--- |
| Backend Test Suite | `.\venv\Scripts\python.exe -m pytest -v` | **26 passed, 1 warning** (176.49s) | Covers legacy `tests/test_pipeline.py` (15 tests) and v2 `tests/test_v2_backend.py` (11 tests) using isolated `data/test_roadsafe_v2.db`. |
| Frontend TypeScript | `npm run lint` (`tsc --noEmit`) | **0 errors** | Verified via `tsc -b && vite build`. |
| Frontend Unit Tests | `npm test -- --run` (`vitest run`) | **1 passed (1)** (31.55s) | `src/test/App.test.tsx` passes; Vitest emits a sandbox `EPERM` warning when probing parent `C:\Users\Erica Work\package.json`. |
| Frontend Production Build | `npm run build` (`tsc -b && vite build`) | **Succeeded** (35.40s) | Outputs code-split chunks to `frontend/dist/`. Main entry chunk: `269.04 kB`. |

---

## 2. Repository Inspection Findings

### 2.1 Git & Environment State
- **Origin Remote:** `https://github.com/pavan-19-m/RoadSafe-AI.git` (fetch & push).
- **Working Tree:** Preserved existing unstaged `requirements.txt` addition (`pydantic-settings==2.16.3`) and branched cleanly to `feature/road-safe-professional-upgrade` from `main` (`7d798bf`).
- **Secrets & `.gitignore`:** `.env`, `storage_objects/`, `data/*.db`, `venv/`, and `frontend/node_modules/` are properly gitignored. No real secrets or credentials are committed; `.env.example` provides safe placeholders.

### 2.2 Fully Implemented & Verified Capabilities
1. **Four Required Tabular Models (No Random Forest):**
   - `backend/app/ml/tabular_models.py`: Logistic Regression (`class_weight="balanced"`), HistGradientBoostingClassifier (`class_weight="balanced"`).
   - `backend/app/ml/kan.py`: Genuine Cox-de Boor B-spline `KANLinear` + `StandaloneKAN`.
   - `backend/app/ml/haka.py`, `autoencoder.py`, `attention.py`: Genuine Hybrid Attention–KAN–Autoencoder (`HAKAModel`) with learnable `feature_pos_embed` in `LatentFeatureAttention`, multi-task classification + MSE reconstruction loss, and 8-configuration ablation study (`saved_models/ablation_results.json`).
2. **Leakage-Free Preprocessing & Evaluation:**
   - `backend/app/ml/preprocessing.py`: Excludes post-outcome leakage columns (`number_of_casualties`, `casualty_severity`, `casualty_class`, `sex_of_casualty`, `age_band_of_casualty`, `work_of_casuality`, `fitness_of_casuality`, `cause_of_accident`) and fits transformers exclusively on the 70% training split.
   - `backend/app/ml/evaluator.py`: Computes Accuracy, Balanced Accuracy, Macro Precision/Recall/F1, Weighted F1, per-class metrics, confusion matrix, Brier score, ECE, training/inference timing, parameter count, and majority-class baseline.
3. **SHAP Natural-Language Explainability:**
   - `backend/app/ml/shap_explainer.py` & `backend/app/services/shap_reasoning_service.py`: Genuine SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`) mapped to an 8-section (A–H) human-readable report organized into Driver, Road, Environmental, Vehicle, and Safety categories with raw input values, explicit increasing/decreasing factors, and strict non-causality rules.
4. **Separated Computer Vision & Genuine Grad-CAM:**
   - `backend/app/ml/image_cnn.py`: `RoadHazardCNN` (`Plain` vs `Pothole`) strictly isolated as a road-surface classifier.
   - `backend/app/ml/accident_cnn.py`: `AccidentSceneCNN` (ResNet18 transfer learning: `Accident` vs `Non_Accident`).
   - `backend/app/ml/object_detector.py`: COCO-pretrained `FasterRCNN-ResNet50-FPN-v2` with IoU deduplication and person posture cues.
   - `backend/app/ml/gradcam.py`: Hook-based `GradCAM` on `conv4` / `layer4` with RGB pre-conversion, `is_constant_heatmap` detection, and saved PNG heatmaps/overlays.
5. **Evidence-Based Structured Image Report & 20+ Image Experiment:**
   - `backend/app/services/structured_report_service.py`: Generates A–F reports using `OBSERVED`, `MODEL DETECTED`, `POSSIBLE`, and `UNKNOWN` tags; explicitly marks helmet, seatbelt, debris, and part-level damage as unsupported when no trained model exists.
   - `backend/app/db/models.py` (`BatchImageExperiment`, `ImageAnalysis`) & `frontend/src/pages/GalleryPage.tsx`: Supports 20+ unique image batch runs with Grad-CAM Studio (live opacity, zoom, fullscreen, side-by-side viewer, search, filters, pagination).
6. **Security, Database, DevOps & UI:**
   - `backend/app/security/`: Argon2 password hashing, JWT access/refresh tokens, CSRF protection, RBAC (`ADMIN`, `ANALYST`, `VIEWER`), upload magic-byte/pixel-bomb validation, and rate limiting.
   - `backend/app/db/models.py`: 12 SQLAlchemy 2.0 tables with foreign keys, indexes, and unique constraints.
   - `frontend/src/`: Unified `#101820` / `#172633` / `#E04F45` / `#F2F4F5` / `#A7B1BA` design system, lazy-loaded routes, 3D landing page with WebGL fallback and `prefers-reduced-motion` support.

---

## 3. Gaps Identified During This Audit

1. **Missing Standardized Documentation Suite:** Several required deliverables under `documentation/` (`project_audit.md`, `implementation_status.md`, `technical_debt.md`, `project_roadmap.md`, `architecture_overview.md`, `documentation/product/*`, `task_tracker.md`, `testing_report.md`, `release_notes.md`) were not yet created at the expected paths.
2. **Legacy Dual-Stack Coexistence:** Legacy `backend/main.py` and `backend/models/` still exist alongside `backend/app/` to keep `tests/test_pipeline.py` passing.
3. **Frontend Test Coverage:** `frontend/src/test/App.test.tsx` only tested the Landing Page; dashboard routing, login form validation, and SHAP/Grad-CAM component rendering needed additional unit tests.
4. **Unverified Synthetic Dataset on Disk:** `data/indian_roads_dataset.csv` remains on disk for legacy compatibility (`test_pipeline.py`), though the active v2 pipeline uses `data/rta_dataset_raw.csv` (12,316 rows, Addis Ababa RTA).
