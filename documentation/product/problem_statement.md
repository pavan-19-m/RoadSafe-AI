# RoadSafe AI — Problem Statement

## 1. Problem Statement
Road traffic accidents cause severe human and economic losses, yet analytical tools used in academic and municipal settings often suffer from three critical flaws:
1. **Opaque Black-Box Predictions:** Standard ML models output severity labels (`Minor`, `Serious`, `Fatal`) without explaining *why* in domain terms understandable to safety analysts.
2. **Methodological Leakage & Fabricated Claims:** Many prototype pipelines leak post-outcome casualty variables into training, evaluate on unstratified or synthetic data, or present road-surface classifiers as accident-severity predictors.
3. **Unverified Visual Attribution:** Computer vision prototypes frequently conflate scene classification with object detection, fabricate heatmaps, or invent unobserved details (e.g., helmet/seatbelt absence or driver negligence) from raw images.

## 2. Current Situation & Root Causes
- Tabular datasets (such as the 12,316-row Addis Ababa RTA dataset) exhibit heavy class imbalance (`Minor` ~84.6%, `Serious` ~14.2%, `Fatal` ~1.2%) and contain post-accident columns (`casualty_severity`, `cause_of_accident`) that leak the target if not excluded.
- Visual accident analysis requires distinct models for scene classification, road-surface hazards, and object detection; using a single binary pothole CNN for all tasks produces misleading results.

## 3. Limitations of Existing Solutions
- Graph-only SHAP plots are difficult for non-ML stakeholders to interpret.
- Most academic demos lack authentication, RBAC, persistent experiment tracking, batch evaluation galleries, and downloadable audit-ready reports.

## 4. Expected Outcomes
- A unified, secure web platform that benchmarks 4 tabular models (LR, HistGBM, Standalone KAN, HAKA) on leakage-free splits, explains predictions via natural-language SHAP, analyzes accident images with genuine Grad-CAM and FasterRCNN, and persists all experiments and reports.
