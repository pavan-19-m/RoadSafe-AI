# RoadSafe AI — Task Tracker

**Branch:** `feature/road-safe-professional-upgrade`
**Last Updated:** 2026-12-11

| Task ID | Description | Priority | Dependencies | Status | Files Changed | Tests Performed | Acceptance Criteria | Remaining Issues |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| **T-01** | Git branch setup & baseline audit | P0 | None | Done | `documentation/project_audit.md`, `implementation_status.md`, `technical_debt.md`, `project_roadmap.md` | `pytest -v` (26 passed), `npm run build` | Clean branch preserving `requirements.txt`; all modules audited with evidence | None |
| **T-02** | System architecture & ER/DFD/deployment diagrams | P0 | T-01 | Done | `documentation/architecture_overview.md` | Manual verification against `backend/app/` & `db/models.py` | Mermaid diagrams match actual implemented stack | None |
| **T-03** | Product, business analysis & FR/NFR specifications | P0 | T-01 | Done | `documentation/product/{vision,problem_statement,stakeholder_analysis,requirements,use_cases,scope,roadmap}.md` | Cross-checked against `tests/test_v2_backend.py` | All FRs/NFRs have IDs, priorities, acceptance criteria, and statuses | None |
| **T-04** | Tabular ML (LR, HistGBM, KAN, HAKA) & ablation verification | P0 | T-01 | Done | `backend/app/ml/{haka,kan,attention,autoencoder,tabular_models,evaluator,trainer}.py` | `test_pipeline.py`, `test_v2_backend.py` | 4 models evaluated on 70/15/15 split; no Random Forest; genuine HAKA + ablation | None |
| **T-05** | SHAP 8-section natural-language explainability | P0 | T-04 | Done | `backend/app/services/shap_reasoning_service.py` | `test_shap_human_readable_reasoning_report` | Class-specific SHAP grouped by Driver/Road/Env/Vehicle/Safety; no fabricated causes | None |
| **T-06** | Separated CNNs (`RoadHazardCNN`, `AccidentSceneCNN`), FasterRCNN-v2 & Grad-CAM | P0 | T-01 | Done | `backend/app/ml/{image_cnn,accident_cnn,object_detector,gradcam}.py`, `structured_report_service.py` | `test_gradcam_real_heatmap`, `test_gradcam_rgba_and_grayscale_handling` | Genuine Grad-CAM + A–F evidence-tagged report | Helmet/seatbelt/debris marked `UNSUPPORTED` (no dataset) |
| **T-07** | 20+ image batch experiment & Grad-CAM Studio gallery | P0 | T-06 | Done | `backend/app/api/v1/images.py`, `frontend/src/pages/GalleryPage.tsx` | `test_image_structured_report_and_20plus_batch_experiment` | 20+ unique images processed, stored, and browsable | CPU inference latency ~5–7s/image |
| **T-08** | Expand frontend unit tests (Landing, Login, SHAP Reasoning) | P1 | T-01 | Done | `frontend/src/test/App.test.tsx` | `npm run lint`, `npm test -- --run`, `npm run build` | 3 frontend unit tests pass; 0 TS errors; clean production bundle | Vitest `EPERM` parent-dir probe warning in Windows sandbox |
| **T-09** | Project management, testing report & release notes | P0 | T-01..T-08 | Done | `documentation/{task_tracker,testing_report,release_notes}.md` | Verified against actual test outputs | All test counts and metrics match observed tool output | None |
| **T-10** | Git commit & push to GitHub origin | P0 | T-09 | In Progress | All staged changes on `feature/road-safe-professional-upgrade` | Pre-push regression run | Clean commit history, no secrets, verified push to `origin` | Pending push |
