# RoadSafe AI 2.0 — Implementation Report

**Branch:** `feature/roadsafe-ai-v2`  
**Date:** 2026-12-10  

---

## 1. Initial Repository Assessment
- Dual architecture present: `backend/app/` (FastAPI v2 modular architecture) alongside legacy `backend/main.py` and `frontend/src/` (React 19 + Vite + TypeScript + Tailwind + Three.js).
- Baseline checks: 23 backend tests passed (but `tests/test_v2_backend.py` mutated `data/roadsafe_v2.db` directly), `tsc --noEmit` passed, `vite build` succeeded with a `722.34 kB` main bundle warning.
- Identified 10 concrete audit issues documented in [`docs/REPOSITORY_AUDIT.md`](REPOSITORY_AUDIT.md).

## 2. Confirmed Bugs & Corrections
- **AUD-01 (`backend/app/ml/gradcam.py`):** Fixed `run_gradcam_inference()` to convert images to `"RGB"` before `eval_transforms` (preventing crashes on grayscale/RGBA PNGs) and exposed `is_constant_heatmap`.
- **AUD-02 (`backend/app/api/v1/images.py`):** Fixed `/api/v1/images/models-info` to accurately report `FasterRCNN-ResNet50-FPN-v2` matching `object_detector.py`.
- **AUD-03 (`backend/app/ml/attention.py`, `haka.py`):** Added learnable `feature_pos_embed` to `LatentFeatureAttention` to break permutation equivariance, added ablation flags (`use_autoencoder`, `use_attention`, `use_residual`) to `HAKAModel`, and executed a full 8-configuration ablation study on the 12,316-row RTA dataset.
- **AUD-04 (`backend/app/ml/evaluator.py`, `trainer.py`):** Added `balanced_accuracy`, `evaluate_majority_baseline`, `brier_score`, `ece`, `training_time_sec`, `inference_time_ms_per_sample`, and `parameter_count`.
- **AUD-05 (`backend/app/services/shap_reasoning_service.py`, `model_service.py`):** Added `model_version`, original raw feature value matching (`_extract_original_value`), and explicit `increasing_factors` / `decreasing_factors` lists.
- **AUD-06 (`tests/test_v2_backend.py`):** Isolated test suite to `sqlite:///./data/test_roadsafe_v2.db` with self-contained dataset/model seeding.
- **AUD-07 / AUD-08 / AUD-09 (`frontend/src/`):**
  - Added `SimulatorPage.tsx` (`/simulator`), `BatchPredictionPage.tsx` (`/batch-prediction`), and `HotspotsPage.tsx` (`/hotspots`).
  - Upgraded `GalleryPage.tsx` into a full **Grad-CAM Studio** with live heatmap opacity slider, zoom (`1x`/`1.5x`/`2x`), fullscreen, and side-by-side Original/Heatmap/Overlay comparison.
  - Added **PDF Report Download** (`GET /api/v1/reports/{id}/download?format=pdf`) using `matplotlib.backends.backend_pdf.PdfPages`.
  - Added `GET /api/v1/models/ablation` and rendered the HAKA Ablation & Majority Baseline table in `ModelsPage.tsx`.
  - Unified dashboard color tokens (`#101820`, `#172633`, `#253A4D`, `#E04F45`, `#F2F4F5`, `#A7B1BA`) across pages and enabled route-level `React.lazy` code splitting (reducing main JS chunk from `722.34 kB` to `269.04 kB`).
- **AUD-10 (`backend/main.py`):** Migrated legacy `@app.on_event("startup")` to `lifespan`.

## 3. Files Created & Modified
- **Created:** `docs/REPOSITORY_AUDIT.md`, `docs/model_evaluation.md`, `docs/IMPLEMENTATION_REPORT.md`, `saved_models/ablation_results.json`, `frontend/src/pages/SimulatorPage.tsx`, `frontend/src/pages/BatchPredictionPage.tsx`, `frontend/src/pages/HotspotsPage.tsx`.
- **Modified:** `backend/app/ml/gradcam.py`, `backend/app/ml/attention.py`, `backend/app/ml/haka.py`, `backend/app/ml/evaluator.py`, `backend/app/ml/trainer.py`, `backend/app/services/shap_reasoning_service.py`, `backend/app/services/model_service.py`, `backend/app/services/dataset_service.py`, `backend/app/api/v1/images.py`, `backend/app/api/v1/models.py`, `backend/app/api/v1/reports.py`, `backend/app/api/v1/datasets.py`, `backend/app/api/v1/predictions.py`, `backend/main.py`, `tests/test_v2_backend.py`, `frontend/src/App.tsx`, `frontend/src/components/Layout.tsx`, `frontend/src/pages/GalleryPage.tsx`, `frontend/src/pages/ModelsPage.tsx`, `frontend/src/pages/ReportsPage.tsx`, `frontend/src/pages/SettingsPage.tsx`, `frontend/src/pages/AnalysisPage.tsx`.

## 4. Unavailable / Scope-Limited Capabilities (Reported Honestly)
- **Helmet, Seatbelt & Part-Level Vehicle Damage Segmentation:** Marked `UNSUPPORTED` in `/api/v1/images/models-info` and structured reports because no labeled helmet/seatbelt or part-damage dataset is present in the repository.
- **Vitest Sandbox Caveat:** `vitest` passes `src/test/App.test.tsx` (1/1 passed) but exits 1 in the restricted sandbox when walking parent directories above the workspace (`EPERM` on `C:\Users\Erica Work\package.json`).

## 5. Exact Execution Instructions (Windows)
```powershell
.\venv\Scripts\python.exe run.py --seed
```
- Backend & compiled SPA: `http://127.0.0.1:8000`
- Demo credentials: `admin@roadsafe.ai` / `Admin@12345`, `analyst@roadsafe.ai` / `Analyst@12345`, `viewer@roadsafe.ai` / `Viewer@12345`

## 6. Faculty Demonstration Workflow
1. **Landing Page (`/`):** Interactive 3D road/vehicle hero, verified benchmark summary, and Launch Workspace.
2. **Overview & Dataset Intelligence (`/dashboard`, `/datasets`, `/analysis`, `/hotspots`):** Inspect Addis Ababa RTA (12,316 rows) quality, missing values, cross-tabulations, and area risk hotspots.
3. **Models & HAKA Ablation (`/models`):** Present the 4-model benchmark + majority baseline + 8-configuration HAKA ablation study.
4. **Prediction, What-If Simulator & SHAP (`/prediction`, `/simulator`, `/explainability/shap`):** Run live inference, compare counterfactual scenarios, and inspect evidence-based 8-section SHAP reasoning.
5. **Accident Intelligence & Grad-CAM Studio (`/images`, `/gallery`):** Analyze accident scenes (ResNet18 + FasterRCNN-ResNet50-FPN-v2) and inspect live-opacity Grad-CAM overlays.
6. **Reports (`/reports`):** Generate and download verified Markdown and PDF evaluation reports.
