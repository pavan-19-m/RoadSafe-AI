# RoadSafe AI — Scope Management

## 1. In-Scope Features
- Tabular severity classification (`Minor`, `Serious`, `Fatal`) using Logistic Regression, HistGradientBoosting, Standalone KAN, and HAKA (Autoencoder + Latent Attention + KAN).
- Leakage-free preprocessing (fit on 70% train only) and stratified 70/15/15 evaluation with calibration metrics and majority-class baseline.
- Genuine class-specific SHAP attribution with 8-section natural-language reasoning reports.
- Separated Computer Vision tasks: `AccidentSceneCNN` (ResNet18), `RoadHazardCNN` (`Plain` vs `Pothole`), and `FasterRCNN-ResNet50-FPN-v2` (vehicles & people).
- Genuine hook-based Grad-CAM heatmaps, overlays, and Grad-CAM Studio viewer.
- Evidence-tagged A–F structured image reports and 20+ unique image batch experiments.
- RBAC authentication, upload security, dataset EDA, hotspot analytics, What-If simulator, batch CSV prediction, and Markdown/PDF report exports.

## 2. Out-of-Scope Features (Explicitly Excluded)
- **Random Forest:** Excluded per model specification.
- **Unverified Detection Tasks:** Helmet, seatbelt, debris, and part-level vehicle damage segmentation are excluded until labeled training datasets are available.
- **Real-Time Emergency Dispatch / Clinical Diagnosis:** System is an academic decision-support prototype, not a life-safety dispatch tool.
- **Unnecessary Infrastructure:** No Kubernetes or microservices mesh; modular monolith with optional Celery/Redis is sufficient.

## 3. Constraints, Assumptions & Risks
- **Data Constraint:** Addis Ababa RTA dataset has severe class imbalance (`Minor` 84.6%, `Fatal` 1.2%) and lacks helmet/seatbelt columns.
- **Compute Constraint:** CPU-only inference for `FasterRCNN-ResNet50-FPN-v2` takes ~5–7s per image.
- **Risk Mitigation:** Balanced class weighting, Macro-F1 / Balanced Accuracy reporting, and explicit `UNKNOWN` / `UNSUPPORTED` tags in all reports.
