# RoadSafe AI — Product Roadmap

## MVP (Completed & Verified)
- Core 4-model tabular benchmark (LR, HistGBM, Standalone KAN, HAKA) on Addis Ababa RTA dataset.
- Leakage-free 70/15/15 pipeline with SHAP natural-language explanations.
- Separated `RoadHazardCNN` and `AccidentSceneCNN` + `FasterRCNN-ResNet50-FPN-v2` + genuine Grad-CAM.
- Evidence-tagged A–F structured reports and 20+ image batch experiment gallery.
- Unified 3D Landing Page and Dashboard with RBAC, What-If Simulator, Batch Prediction, Hotspots, and PDF/MD Reports.

## Post-MVP / Future Enhancements
1. **Labeled Safety-Gear & Damage Datasets:** Integrate verified helmet, seatbelt, and vehicle part-damage datasets before enabling those detectors.
2. **GPU / ONNX Inference Acceleration:** Export `FasterRCNN-ResNet50-FPN-v2` and `ResNet18` to ONNX Runtime for faster batch image processing.
3. **Multi-Region Dataset Onboarding:** Support additional open government crash schemas with automated column-mapping profiles.
4. **Full Containerized Staging Verification:** Automated smoke tests against the full `docker-compose.yml` PostgreSQL + Redis + MinIO stack in CI.
