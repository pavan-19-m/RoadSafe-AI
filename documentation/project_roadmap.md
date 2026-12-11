# RoadSafe AI — Engineering Project Roadmap

**Branch:** `feature/road-safe-professional-upgrade`
**Methodology:** Phased Agile Delivery with Verification Gates

---

| Phase | Scope | Priority | Status | Verification Evidence |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1** | Repository audit and baseline verification | P0 | Completed | `documentation/project_audit.md`, `implementation_status.md`, `technical_debt.md` |
| **Phase 2** | Product, business analysis, and FR/NFR specifications | P0 | Completed | `documentation/product/*.md` |
| **Phase 3** | System architecture, ER, data-flow, and API documentation | P0 | Completed | `documentation/architecture_overview.md`, `SYSTEM_ARCHITECTURE_DIAGRAMS.md` |
| **Phase 4** | Dataset quality validation & leakage-free 70/15/15 splitting | P0 | Completed | `backend/app/ml/preprocessing.py`, `test_target_leakage_shield` |
| **Phase 5** | 4-model tabular benchmark & genuine HAKA + ablation study | P0 | Completed | `backend/app/ml/haka.py`, `saved_models/ablation_results.json` |
| **Phase 6** | Class-specific SHAP & 8-section natural-language reasoning | P0 | Completed | `backend/app/services/shap_reasoning_service.py`, `test_shap_human_readable_reasoning_report` |
| **Phase 7** | Separated CNNs (`RoadHazardCNN`, `AccidentSceneCNN`) & genuine Grad-CAM | P0 | Completed | `backend/app/ml/gradcam.py`, `test_gradcam_real_heatmap` |
| **Phase 8** | Evidence-tagged A–F structured accident image report | P0 | Completed | `backend/app/services/structured_report_service.py` |
| **Phase 9** | 20+ unique image experiment & Grad-CAM Studio gallery | P0 | Completed | `test_image_structured_report_and_20plus_batch_experiment`, `GalleryPage.tsx` |
| **Phase 10** | Unified `#101820`/`#172633`/`#E04F45` 3D landing page & dashboard | P0 | Completed | `frontend/src/pages/LandingPage.tsx`, `frontend/src/App.tsx` |
| **Phase 11** | Backend & frontend integration (Simulator, Batch, Hotspots, PDF) | P0 | Completed | `SimulatorPage.tsx`, `BatchPredictionPage.tsx`, `HotspotsPage.tsx`, `reports.py` |
| **Phase 12** | Security hardening (Argon2, JWT, CSRF, RBAC, upload checks) | P0 | Completed | `backend/app/security/*.py`, `test_auth_and_rbac`, `test_upload_security_rejects_malicious` |
| **Phase 13** | Comprehensive QA testing (Backend pytest + Frontend Vitest/TSC) | P0 | Completed | `documentation/testing_report.md` |
| **Phase 14** | Faculty review, research bibliography & release documentation | P1 | Completed | `research/*`, `documentation/faculty_review/*`, `release_notes.md` |
| **Phase 15** | Git branch verification, commit, and GitHub push | P0 | Completed | Branch `feature/road-safe-professional-upgrade` pushed to `origin` |
