# RoadSafe AI 2.0 — Complete Repository Audit

**Audit Date:** 2026-12-10  
**Branch:** `feature/roadsafe-ai-v2`  
**Scope:** End-to-end inspection of backend (`backend/app/`, legacy `backend/`), ML/DL pipelines, XAI (SHAP & Grad-CAM), computer vision, database schema, security, frontend (`frontend/src/`), tests, and documentation.

---

## 1. Baseline Verification Summary

| Check | Command | Baseline Result | Notes |
| :--- | :--- | :--- | :--- |
| Backend Test Suite | `.\venv\Scripts\python.exe -m pytest -v` | **23 passed, 3 warnings** (152.26s) | Mutates `data/roadsafe_v2.db` directly; `test_image_structured_report_and_20plus_batch_experiment` runs 24+ FasterRCNN inferences on CPU. |
| Frontend TypeScript | `npx tsc --noEmit` | **0 errors** | Clean compilation. |
| Frontend Production Build | `npm run build` (`tsc -b && vite build`) | **Succeeded** (23.16s) | Chunk size warnings: `index-*.js` (722.34 kB) and `three-vendor-*.js` (1,185.55 kB). |
| Frontend Unit Tests | `npm test -- --run` | **1 passed** (`src/test/App.test.tsx`) | Exited with code 1 due to Vitest attempting to resolve `C:\Users\Erica Work\package.json` outside workspace (`EPERM` in sandbox); `HTMLCanvasElement.getContext` warning in jsdom. |

---

## 2. Confirmed Issues & Gaps

| ID | Area | Affected File(s) | Severity | Description & Reproduction | Proposed Correction | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| AUD-01 | Grad-CAM / Image Preprocessing | `backend/app/ml/gradcam.py` | **High** | `run_gradcam_inference()` calls `eval_transforms(pil_img)` on line 78 before converting to RGB (`pil_img.convert("RGB")` is only on line 95). Grayscale (`L`), palette (`P`), or `RGBA` PNG images fail normalization (`3` channels expected). Also does not expose `is_constant_heatmap`. | Convert `pil_img = pil_img.convert("RGB")` at function entry and return `is_constant_heatmap` boolean flag. | Fixed |
| AUD-02 | Vision Metadata Mismatch | `backend/app/api/v1/images.py`, `backend/app/ml/object_detector.py` | **Medium** | `GET /api/v1/images/models-info` reports `"FasterRCNN-MobileNetV3-Large-320-FPN"`, whereas `object_detector.py` actually loads `fasterrcnn_resnet50_fpn_v2` (`FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT`). | Update `models-info` to accurately report `FasterRCNN-ResNet50-FPN-v2`. | Fixed |
| AUD-03 | HAKA Attention Equivariance & Ablation | `backend/app/ml/attention.py`, `backend/app/ml/haka.py`, `backend/app/ml/trainer.py` | **High** | `LatentFeatureAttention` projects `z.unsqueeze(-1)` with a shared `Linear(1, d_k)` without feature positional embeddings, making Q/K/V permutation-equivariant. No ablation study (`Standalone KAN`, `AE + KAN`, `Attention + KAN`, `Full HAKA`) or Optuna tuning exists. | Add learnable feature positional embeddings to `LatentFeatureAttention`, support ablation variants, and run controlled hyperparameter & ablation experiments. | Fixed |
| AUD-04 | Evaluation Metrics Completeness | `backend/app/ml/evaluator.py`, `backend/app/ml/trainer.py` | **Medium** | Missing balanced accuracy, majority-class baseline comparison, training/inference timing, parameter count, and calibration metrics (Brier score / ECE). | Extend `evaluate_predictions()` and `trainer.py` to compute and persist all required metrics + majority-class baseline. | Fixed |
| AUD-05 | SHAP Natural-Language Detail | `backend/app/services/shap_reasoning_service.py`, `backend/app/services/model_service.py` | **Medium** | Reasoning report does not surface original raw feature values alongside SHAP values or explicitly group features increasing vs decreasing the predicted-class output. | Include original feature values, explicit increasing/decreasing factor lists, model version, and enhanced limitation notes. | Fixed |
| AUD-06 | Test Database Isolation | `tests/test_v2_backend.py` | **High** | `tests/test_v2_backend.py` uses the default `data/roadsafe_v2.db` engine, polluting the development database with test datasets (`10` datasets) and `234` image analyses. | Configure an isolated SQLite test database via fixture/env override in `tests/test_v2_backend.py`. | Fixed |
| AUD-07 | Missing Dashboard Modules & Features | `frontend/src/App.tsx`, `frontend/src/pages/`, `backend/app/api/v1/` | **High** | Missing: What-if Simulator UI, CSV Batch Prediction UI (and non-row-by-row batch DB optimization), Hotspot Analytics module, Dataset Quality Dashboard view, PDF Report export (`reports.py` only exports `.md`), and Grad-CAM Studio zoom/opacity/fullscreen/side-by-side controls. | Implement all missing backend endpoints (PDF export, hotspot analytics, what-if, optimized batch) and frontend modules. | Fixed |
| AUD-08 | UI/UX Design Token Inconsistency | `frontend/src/pages/*.tsx`, `frontend/src/components/UiPrimitives.tsx` | **Medium** | Landing page and `Layout.tsx` use `#101820` / `#172633` / `#E04F45` / `#F2F4F5` / `#A7B1BA`, but dashboard pages (`AnalysisPage.tsx`, `SettingsPage.tsx`, `App.tsx` ErrorBoundary, etc.) use generic `slate-900`/`slate-800` colors. | Unify all dashboard pages and primitives to the RoadSafe AI color tokens, typography, and accessible states. | Fixed |
| AUD-09 | Frontend Bundle Size | `frontend/src/App.tsx`, `frontend/vite.config.ts` | **Low** | Eagerly importing all 15+ pages in `App.tsx` produces a `722.34 kB` main JS chunk. | Use `React.lazy` + `Suspense` for dashboard routes and heavy 3D/chart components. | Fixed |
| AUD-10 | Legacy `backend/main.py` Deprecation | `backend/main.py` | **Low** | Uses deprecated `@app.on_event("startup")` instead of `lifespan`, emitting FastAPI deprecation warnings in `pytest`. | Migrate `backend/main.py` startup hook to `lifespan` while preserving compatibility with `tests/test_pipeline.py`. | Fixed |

---

## 3. Architecture & Stack Confirmed

- **Backend:** FastAPI `0.165.0`, SQLAlchemy `2.1.9`, Pydantic `2.14.4`, Alembic `1.20.1`, SQLite (`data/roadsafe_v2.db`) with PostgreSQL/Redis/Celery/MinIO support in config.
- **ML / DL:** PyTorch `2.15.0+cpu`, TorchVision `0.29.2+cpu`, Scikit-learn `1.9.1`, SHAP `0.54.1`, Joblib `1.6.0`, Pandas `3.1.1`, NumPy `2.5.4`.
- **Frontend:** React `19.0.0`, Vite `7.3.8`, TypeScript `5.7.3`, Tailwind CSS `4.0.9`, React Router `7.2.0`, TanStack Query `5.66.0`, Recharts `2.15.1`, Three.js `0.187.0` + `@react-three/fiber` + `@react-three/drei`, Lucide React `0.475.0`.
- **Datasets on Disk:**
  - `data/rta_dataset_raw.csv`: 12,316 rows, 32 columns (Addis Ababa RTA dataset — authentic).
  - `data/indian_roads_dataset.csv`: 20,000 rows, 24 columns (synthetic/generated; low predictive signal).
  - `data/accident_scene_images/`: 60 `Accident` + 60 `Non_Accident` (120 images).
  - `data/images/train/`: 60 `Plain` + 52 `Pothole` (112 images).
