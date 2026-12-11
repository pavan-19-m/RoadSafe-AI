# RoadSafe AI — Quality Assurance & Testing Report

**Test Date:** 2026-12-11
**Branch:** `feature/road-safe-professional-upgrade`

---

## 1. Summary of Executed Verification Suites

| Suite | Command | Outcome | Scope & Notes |
| :--- | :--- | :--- | :--- |
| **Backend Pytest Suite** | `.\venv\Scripts\python.exe -m pytest -v` | **26 passed, 1 warning** (176.49s) | 15 legacy/pipeline tests (`tests/test_pipeline.py`) + 11 v2 API/ML/CV/XAI/Security tests (`tests/test_v2_backend.py`) using isolated `data/test_roadsafe_v2.db`. |
| **Frontend TypeScript Check** | `cd frontend; npm run lint` (`tsc --noEmit`) | **0 errors** | Full strict TypeScript check across `frontend/src/`. |
| **Frontend Unit Tests** | `cd frontend; npm test -- --run` (`vitest run`) | **3 passed (3)** (26.29s) | `src/test/App.test.tsx`: Landing Page WebGL fallback, LoginPage auth/registration toggle, and `ShapReasoningReport` 8-section rendering. |
| **Frontend Production Build** | `cd frontend; npm run build` (`tsc -b && vite build`) | **Succeeded** (23.69s) | Emits code-split bundle to `frontend/dist/` (main entry chunk: `269.04 kB`). |

---

## 2. Backend Test Coverage Breakdown (`pytest`)

### `tests/test_pipeline.py` (15 passed)
- `TestDataProcessingAndLeakage`: Label mapping, preprocessor fit/transform, target leakage shield.
- `TestTabularModels`: Logistic Regression, Gradient Boosting, Standalone KAN, HAKA forward & multi-task loss.
- `TestImageCNNAndGradCAM`: `RoadHazardCNN` forward pass and hook-based `GradCAM` heatmap generation.
- `TestLocationAnalysis`: Accident hotspot computation.
- `TestBackendAPIHandlers`: Dashboard stats, image samples/Grad-CAM, model comparison, Review 1 rubric endpoint, and 4-model tabular prediction.

### `tests/test_v2_backend.py` (11 passed)
- `test_health_and_ready`: `/api/v1/health` and `/api/v1/ready` DB/storage readiness.
- `test_auth_and_rbac`: Argon2 login, JWT/CSRF enforcement, `VIEWER` vs `ANALYST` vs `ADMIN` role boundaries.
- `test_upload_security_rejects_malicious`: Rejects spoofed extensions/magic bytes and invalid payloads.
- `test_preprocessing_leakage_and_models`: Verifies 70/15/15 split, train-only fit, and 4-model pipeline.
- `test_gradcam_real_heatmap`: Verifies genuine Grad-CAM PNG heatmap and overlay generation.
- `test_end_to_end_api_dataset_eda_and_report`: Dataset upload, EDA, and Markdown report generation.
- `test_image_structured_report_and_20plus_batch_experiment`: 20+ unique image batch experiment, `AccidentSceneCNN` + `FasterRCNN-ResNet50-FPN-v2`, and A–F evidence-tagged report.
- `test_shap_human_readable_reasoning_report`: Verifies 8-section SHAP natural-language report and non-causality guardrails.
- `test_haka_ablation_modes_and_evaluator_metrics`: Verifies HAKA ablation flags and calibration/baseline metrics.
- `test_gradcam_rgba_and_grayscale_handling`: Verifies RGBA/Grayscale PNG safety in `run_gradcam_inference()`.
- `test_pdf_report_hotspots_ablation_and_batch_predict`: Verifies PDF report export, hotspot analytics, `/models/ablation`, and vectorized batch CSV prediction.

---

## 3. Known Environment Caveat
- In the Windows restricted sandbox, `vitest` emits an `EPERM: open C:\Users\Erica Work\package.json` warning while probing parent directories outside the workspace and exits with code 1 despite all `3 passed (3)` assertions succeeding. Linux CI (`.github/workflows/ci.yml`) is unaffected.
