# RoadSafe AI — Release Notes

**Release Version:** 2.0.0-upgrade
**Branch:** `feature/road-safe-professional-upgrade`
**Date:** 2026-12-11

---

## Highlights

1. **Complete Engineering & Product Documentation Suite:**
   - Added standardized audit and architecture deliverables (`documentation/project_audit.md`, `implementation_status.md`, `technical_debt.md`, `project_roadmap.md`, `architecture_overview.md`).
   - Added full product management and requirements specifications (`documentation/product/{vision,problem_statement,stakeholder_analysis,requirements,use_cases,scope,roadmap}.md`).
   - Added project management and QA tracking (`documentation/task_tracker.md`, `testing_report.md`, `release_notes.md`).

2. **Verified AI/ML & Explainability Core (Existing v2 + Validated):**
   - **Tabular Models:** Logistic Regression, HistGradientBoostingClassifier, Standalone KAN (Cox-de Boor B-splines), and HAKA (Autoencoder + LatentFeatureAttention with positional embeddings + KAN) with 8-configuration ablation study (`saved_models/ablation_results.json`).
   - **SHAP Reasoning:** 8-section (A–H) natural-language explanation grounded in class-specific SHAP values with strict non-causality boundaries.
   - **Computer Vision & Grad-CAM:** Separated `AccidentSceneCNN` (ResNet18), `RoadHazardCNN` (`Plain` vs `Pothole`), and `FasterRCNN-ResNet50-FPN-v2` with genuine hook-based Grad-CAM, RGB/RGBA/Grayscale safety, and evidence-tagged A–F structured reports.
   - **20+ Image Experiment & Grad-CAM Studio:** Persistent batch image experiments with live opacity, zoom, fullscreen, and side-by-side comparison.

3. **Frontend Testing & Build Verification:**
   - Expanded `frontend/src/test/App.test.tsx` to cover 3 test suites (Landing Page WebGL fallback, LoginPage auth/registration toggle, and `ShapReasoningReport` 8-section rendering).
   - Verified `tsc --noEmit` (0 errors), `vitest run`, and `vite build` code-split production bundle.
