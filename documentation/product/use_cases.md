# RoadSafe AI — Core Use Cases & User Journeys

## UC-01: Single & Counterfactual Accident Severity Prediction with SHAP
- **Actor:** Traffic Safety Analyst (`ANALYST` / `ADMIN`)
- **Preconditions:** Authenticated user; active tabular model (`HAKA`, `Standalone KAN`, `HistGBM`, or `Logistic Regression`) trained on Addis Ababa RTA dataset.
- **Main Flow:**
  1. Analyst navigates to `/prediction` or `/simulator`.
  2. Selects model and enters road, environmental, vehicle, and driver attributes.
  3. System runs inference and computes class-specific SHAP values.
  4. UI displays predicted class (`Minor`, `Serious`, `Fatal`), class probabilities, and the 8-section natural-language SHAP report grouped by Driver, Road, Environmental, Vehicle, and Safety factors.
- **Postconditions:** Prediction and explanation are persisted in `predictions` table.

## UC-02: Batch CSV Severity Scoring
- **Actor:** Traffic Safety Analyst
- **Main Flow:**
  1. Analyst uploads a CSV file on `/batch-prediction`.
  2. System validates file size/type, transforms rows using the training-fitted preprocessor, and runs vectorized prediction.
  3. Summary counts and per-row predictions are returned and downloadable.

## UC-03: Visual Accident Scene Analysis & Genuine Grad-CAM
- **Actor:** Researcher / Analyst
- **Main Flow:**
  1. User uploads an accident image on `/images`.
  2. System validates magic bytes and pixel limits (`MAX_IMAGE_PIXELS`), converts to RGB, and runs `AccidentSceneCNN` (ResNet18) + `layer4` Grad-CAM, `FasterRCNN-ResNet50-FPN-v2` object detection, and secondary `RoadHazardCNN` pavement check.
  3. System generates an evidence-tagged A–F structured report (`OBSERVED`, `MODEL DETECTED`, `POSSIBLE`, `UNKNOWN`).
  4. User inspects Original, Heatmap, and Overlay in `/gallery` (Grad-CAM Studio) with live opacity, zoom, and fullscreen controls.

## UC-04: 20+ Unique Image Batch Experiment
- **Actor:** ML Researcher
- **Main Flow:**
  1. Researcher triggers a batch experiment (`>= 20` unique images) via `/images` or `/experiments`.
  2. System processes each image, records ground-truth comparisons where available, and persists a `BatchImageExperiment` summary.
  3. Researcher reviews accuracy (on labeled subsets only) and browses individual overlays in `/gallery`.

## UC-05: Model Training, HAKA Ablation & Report Export
- **Actor:** ML Researcher / Reviewer
- **Main Flow:**
  1. User inspects dataset EDA (`/datasets`, `/analysis`, `/hotspots`) and 4-model + HAKA ablation benchmarks (`/models`).
  2. Analyst generates an evaluation report (`/reports`) and downloads it as Markdown or PDF.
