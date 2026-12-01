# RoadSafe AI — Technical Audit Report

**Audit Date:** 2026-11-28  
**Scope:** Complete end-to-end technical inspection of datasets, ML/DL models, training & evaluation pipelines, XAI (SHAP & Grad-CAM), automated tests, backend API, frontend UI, and documentation.  
**Audit Method:** Direct file inspection and live execution of Python/unittest diagnostics on the repository as-is. No features were added, no synthetic data was generated, and no results were fabricated.

---

## 1. Verified Working Components

1. **Tabular Preprocessing & Leakage Guard (`backend/data_processing.py`)**
   - `prepare_train_test_split()` (`lines 200-222`) performs a stratified 80/20 split (`train_test_split(..., test_size=0.2, random_state=42, stratify=y)`) **before** fitting `AccidentDataPreprocessor` (`StandardScaler` + `OneHotEncoder`) on `X_train_df` only, then transforming `X_test_df`.
   - `LEAKAGE_COLUMNS` (`lines 46-58`) excludes `accident_id`, `casualties`, `risk_score`, `cause`, `date`, `time`, `city`, `state`, `latitude`, `longitude`, and `festival` from `NUMERIC_FEATURES + CATEGORICAL_FEATURES` (`lines 27-44`).
   - Verified `LABEL_MAPPING` (`lines 14-19`) maps `minor -> 0`, `major/serious -> 1`, `fatal -> 2`.

2. **Four Tabular Model Implementations (`backend/models/`)**
   - **Model 1 — Logistic Regression (`backend/models/tabular_models.py:20-38`):** Genuine `sklearn.linear_model.LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs", random_state=42)`. Checkpoint saved at `saved_models/logistic_regression.joblib`.
   - **Model 2 — Gradient Boosting (`backend/models/tabular_models.py:41-61`):** Genuine `sklearn.ensemble.HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_depth=8, min_samples_leaf=20, class_weight="balanced", random_state=42)`. Random Forest is **not** used. Checkpoint saved at `saved_models/gradient_boosting.joblib`.
   - **Model 3 — Standalone KAN (`backend/models/kan.py:20-164`):** Genuine Kolmogorov-Arnold Network with Cox-de Boor B-spline recursion (`b_splines`, `lines 20-53`) and `KANLinear` (`lines 56-114`) combining `F.linear(F.silu(x), base_weight)` with learnable spline coefficients (`spline_weight`, `spline_scaler`, `grid_size=5`, `spline_order=3`). Checkpoint saved at `saved_models/standalone_kan.pt`.
   - **Model 4 — Proposed HAKA (`backend/models/haka.py:24-118`):** Genuinely integrates:
     - `Autoencoder` (`backend/models/autoencoder.py:58-79`): `Encoder` (`input_dim -> 64 -> 32 -> 16`) and `Decoder` (`16 -> 32 -> 64 -> input_dim`) with MSE reconstruction loss.
     - `LatentFeatureAttention` (`backend/models/attention.py:11-43`): Sigmoid feature gate + scaled dot-product gating + residual `LayerNorm`.
     - Two `KANLinear` layers (`kan1`, `kan2`) + `LayerNorm` + linear classification head (`classifier`).
     - Joint multi-task loss (`backend/models/haka.py:86-106`): `cls_loss + 0.15 * rec_loss`. Checkpoint saved at `saved_models/haka_model.pt`.

3. **Image CNN & Genuine Grad-CAM (`backend/models/image_cnn.py`, `backend/image_processing.py`, `backend/gradcam.py`)**
   - `RoadHazardCNN` (`backend/models/image_cnn.py:15-60`) is a 4-layer Conv2d network (`3 -> 32 -> 64 -> 128 -> 256`) with `AdaptiveAvgPool2d((1, 1))` and a 2-class head (`Plain` vs `Pothole`).
   - `saved_models/road_hazard_cnn.pt` contains trained weights over 6 epochs (89 train / 23 val images), achieving `final_val_acc: 0.7826` (78.3%).
   - `backend/gradcam.py` implements genuine `GradCAM` (`lines 21-79`): registers forward and backward hooks on `model.conv4`, backpropagates the target class logit, global-average-pools gradients (`alpha_k`), computes `ReLU(sum(alpha_k * activations))`, resizes to `224x224`, applies the `jet` colormap, and blends `0.55 * orig + 0.45 * heatmap`. Executed and verified returning valid base64 PNGs.

4. **Backend Evaluation & Prediction Core (`backend/evaluation.py`, `backend/main.py`, `backend/database.py`)**
   - `evaluate_single_model()` and `compare_all_four_models()` (`backend/evaluation.py:27-102`) compute real Scikit-learn metrics on `y_test` (`N=4,000`) and write `saved_models/latest_metrics.json`.
   - `POST /api/predict` (`backend/main.py:362-437`) loads each of the 4 trained models, transforms inputs with `saved_models/preprocessor.joblib`, computes real class probabilities, and persists records to `data/roadsafe.db` via `backend/database.py`.

---

## 2. Components That Partially Work

1. **SHAP Explainability (`backend/explainability.py`)**
   - `get_global_importance()` (`lines 50-91`) executes `shap.KernelExplainer` on 30 samples (`nsamples=50`) and produces real feature importance percentages (verified via execution on `Gradient Boosting` and `Standalone KAN`).
   - **Partial/Broken parts:**
     - `TreeExplainer` (`line 55`) checks `if "gradient_boosting" in self.model_type`, but `backend/main.py:448` passes `actual_model_name = "Gradient Boosting"` (with a space). Thus `TreeExplainer` is **never executed** and always falls back to `KernelExplainer`.
     - `LinearExplainer` is claimed in the module docstring (`line 6`) for Logistic Regression, but is **not implemented**.
     - `explain_instance()` (`lines 93-121`) does **not** use `shap`; it performs single-feature perturbation against `np.median(self.background[:, i])`. Worse, `backend/main.py:415` instantiates `RoadSafeXAI` without `background_data`, so `self.background` defaults to `np.zeros((1, 32))`, meaning every feature is simply zeroed out one at a time.

2. **Location & Hotspot Analysis (`backend/location_analysis.py`)**
   - `analyze_accident_hotspots()` (`lines 13-75`) computes real aggregations by `city` and `(city, road_type)` from the loaded CSV.
   - However, because the CSV has uniform synthetic-like city/severity distributions (~15% fatal everywhere), all corridors show nearly identical ~15% fatal rates, and the frontend only renders `high_risk_corridors` while ignoring `city_hotspots`.

3. **Frontend Dashboard (`frontend/dist/index.html`)**
   - `POST /api/predict` and `POST /api/image/classify-gradcam` communicate with the real backend and display returned predictions/images.
   - However, `initDashboard()`, Data Management, 4-Model Comparison, and Academic Review tabs suffer from severe integration bugs and hardcoded placeholders (detailed in Section 9).

---

## 3. Broken Components

1. **React Source Code (`frontend/src/`) Cannot Build or Run**
   - `frontend/src/App.jsx` (`lines 2-7`) imports `DashboardView`, `ModelComparisonView`, `SeverityPredictionView`, `RoadHazardView`, and `AcademicReviewView` from `./components/`.
   - Inspecting `frontend/src/components/` shows **only `Sidebar.jsx` exists**. All 5 view components are missing, and `frontend/node_modules/` does not exist. `frontend/dist/index.html` was hand-written separately and is not a compiled Vite/React bundle.

2. **`run.py` Retraining Path Crashes (`run.py:81`)**
   - `run.py` line 81 calls `train_all_tabular_models(epochs=12, batch_size=128)` **without** the required first positional argument `df` (`backend/training.py:49-55`). Running `python run.py --train` or running without saved checkpoints will immediately raise `TypeError: train_all_tabular_models() missing 1 required positional argument: 'df'`.

3. **Frontend Dashboard KPI Cards & Data Preview Broken (`frontend/dist/index.html`)**
   - **Dashboard KPIs (`lines 1040-1044`):** `GET /api/dashboard/stats` (`backend/main.py:138-142`) returns `severity_distribution` as a **list** (`[{"severity": "Minor", "count": 11025, ...}, ...]`). `frontend/dist/index.html:1040` reads `stats.severity_distribution.Minor` (which is `undefined` on an Array) and silently displays hardcoded wrong fallback numbers (`11,027`, `5,993`, `2,980` instead of `11,025`, `5,988`, `2,987`).
   - **Data Preview (`line 1054`):** `GET /api/data/preview` (`backend/main.py:190`) returns `"preview_records": [...]`. `frontend/dist/index.html:1054` reads `preview.records || []` (`undefined`), leaving the Data Management table stuck on `"Fetching dataset preview..."`.

4. **Frontend Sample Image Selector Labels Wrong (`frontend/dist/index.html:895-900`)**
   - The dropdown hardcodes `0` as `"Sample 1 (Pothole Hazard - Real Road)"` and `1` as `"Sample 2 (Plain Asphalt Road)"` without calling `GET /api/image/samples`.
   - `collect_image_dataset()` (`backend/image_processing.py:64-75`) iterates `Plain` first (60 images), so `sample_id=0, 1, 2, 3` are **all `Plain` images**, not Pothole images.

---

## 4. Unverified Claims

1. **Dataset Authenticity (`data/indian_roads_dataset.csv`)**
   - `README.md`, `REVIEW_1_RUBRIC_DOCUMENTATION.md`, and `FACULTY_REVIEW_PREPARATION.md` claim `indian_roads_dataset.csv` is an "authentic Indian road accident dataset" without citing any original publisher, URL, or license.
   - **Empirical evidence strongly indicates it is synthetic/generated:**
     - `20,000` rows distributed almost uniformly across 8 cities (`Chandigarh: 2577`, `Chennai: 2575`, `Kolkata: 2559`, `Pune: 2517`, `Mumbai: 2492`, `Bangalore: 2438`, `Delhi: 2433`, `Hyderabad: 2409` — ~2,500 each).
     - Severity proportions are statistically identical across `road_type` (`highway: 14.9% fatal / 29.7% major / 55.4% minor`; `rural: 14.5% / 30.3% / 55.1%`; `urban: 15.4% / 29.8% / 54.8%`) and `weather` (`clear: 14.8% / 30.1% / 55.0%`; `fog: 15.0% / 29.8% / 55.2%`; `rain: 15.0% / 29.9% / 55.1%`).
     - `mutual_info_classif` across all 32 preprocessed features vs `target` yields **max MI = `0.01060`** and **mean MI = `0.00312`** (near zero predictive signal).
     - `run.py:52-55` also calls `generate_synthetic_dataset()` if the CSV is missing and prints `"[+] Saved authentic dataset"`.

2. **Image Dataset Source (`data/images/train/`)**
   - Contains 60 `Plain` (`a *.jpg`) and 52 `Pothole` (`p *.jpg`) images (112 total), but no dataset source, URL, publisher, or license is documented anywhere in the repository.

3. **Hardcoded Prevention Insights (`backend/main.py:471-500`)**
   - `GET /api/xai/prevention-insights` returns fabricated static statistics (`"2.8x higher fatal risk"`, `"3.1x higher multi-vehicle collisions"`, `"42% reduction in severe collisions"`) that are **not** computed from the dataset.

4. **Published Metrics Mismatch in Frontend & Docs**
   - `saved_models/latest_metrics.json` records:
     - **Standalone KAN:** `accuracy: 0.3872`, `macro_precision: 0.3316`, `macro_recall: 0.3333`, `macro_f1: 0.3291`, `weighted_f1: 0.3975`, `Minor F1: 0.5176`, `Serious F1: 0.2803`, `Fatal F1: 0.1893`.
     - **Logistic Regression:** `accuracy: 0.3115`, `macro_precision: 0.3124`, `macro_recall: 0.3078`, `macro_f1: 0.2903`, `weighted_f1: 0.3331`.
     - **Gradient Boosting:** `accuracy: 0.3063`, `macro_precision: 0.3192`, `macro_recall: 0.3135`, `macro_f1: 0.2885`, `weighted_f1: 0.3302`.
     - **Proposed HAKA:** `accuracy: 0.257`, `macro_precision: 0.3269`, `macro_recall: 0.3265`, `macro_f1: 0.2578`, `weighted_f1: 0.264`, `Minor F1: 0.2669`, `Serious F1: 0.275`, `Fatal F1: 0.2316`.
   - `frontend/dist/index.html:710-751`, `README.md`, and `FACULTY_REVIEW_PREPARATION.md` publish **wrong numbers** (e.g., Standalone KAN `weighted_f1: 0.3340`, `Minor F1: 0.4812`, `Serious F1: 0.2910`, `Fatal F1: 0.2150`; HAKA `macro_precision: 0.2610`, `weighted_f1: 0.2740`, `Minor F1: 0.3510`).
   - Documentation also claims `D = 20` preprocessed features (`FACULTY_REVIEW_PREPARATION.md`, `SYSTEM_ARCHITECTURE_DIAGRAMS.md`), whereas `latest_metrics.json:343-376` has **32** `feature_names`.
   - Documentation claims 12/15 epochs (`run.py`, `REVIEW_1_RUBRIC_DOCUMENTATION.md`), whereas `train_all.py:23` and `latest_metrics.json:284-341` ran **8 epochs**.

---

## 5. Missing Datasets

1. **Verified Real-World Tabular Accident Dataset:** No documented, genuinely predictive road accident dataset (e.g., MoRTH/Karnataka/Bengaluru open data or documented Kaggle/UCI accident dataset with real feature-target signal) is present. The current `data/indian_roads_dataset.csv` lacks provenance and has near-zero feature-target mutual information (`max MI = 0.0106`).
2. **Separate Held-Out Image Test Set:** `data/images/` only contains `train/Plain` and `train/Pothole` (112 images total). There is no `val/` or `test/` directory on disk; `train_image_cnn` splits the 112 images into 89 train / 23 val with no independent test set.

---

## 6. Invalid or Unsupported Model Implementations

1. **HAKA `LatentFeatureAttention` (`backend/models/attention.py:29-43`):**
   - Computes `scores = torch.sum(q * k, dim=-1, keepdim=True) * scale`, which collapses the entire `16`-dim latent vector into a **single scalar** per sample rather than computing feature-to-feature attention weights, and returns `gate_weights` as `attention_weights`. While mathematically valid as a gated residual block, describing it as multi-head or token-level self-attention is overstated.
2. **Low Tabular Accuracy (~25.7%–38.7%) Misattributed in Docs:**
   - Docs attribute Standalone KAN's 38.7% vs HAKA's 25.7% to KAN's B-spline expressiveness over HAKA's bottleneck. In reality, because `indian_roads_dataset.csv` has ~0 mutual information and all models use class-balanced weights on a 55%/30%/15% imbalanced target, **all four models perform near/below majority-class baseline (55.1%)**.

---

## 7. Incorrect Evaluation Methodology

1. **Test Set Used as Validation Set During HAKA Training (`backend/training.py:123, 148-158`):**
   - `val_ds` is built directly from `(X_test, y_test)` and evaluated every epoch inside the training loop (`val_loss`, `val_acc`). There is no separate train/validation/test split (e.g., 70/15/15).
2. **CNN Evaluated on Validation Split Only (`backend/image_processing.py:90-162`):**
   - With only 112 images, `final_val_acc = 0.7826` is measured on just 23 validation images (and at the final epoch 6 rather than best checkpoint, since `best_acc` on `line 104` is initialized and never used).
3. **Silent Random/Zero-Baseline Perturbation in `explain_instance` (`backend/main.py:415`):**
   - `RoadSafeXAI` is initialized without `background_data`, making local explanations compare against an all-zero vector in standardized space rather than training distribution baselines or Shapley values.

---

## 8. Test Results

Executed `.\venv\Scripts\python.exe -m unittest tests/test_pipeline.py -v`:
- **Result:** `Ran 15 tests in 12.692s` — **`OK` (15 passed, 0 failed)**.
- **Audit of Test Quality (`tests/test_pipeline.py`):**
  - `TestBackendAPIHandlers` (`lines 215-272`) calls Python functions directly (`get_dashboard_stats()`, `predict_severity()`, etc.) rather than testing HTTP routes via `FastAPI TestClient`.
  - **Untested routes/paths:** `POST /api/data/upload`, `GET /api/data/preview`, `GET /api/eda/severity-by-feature`, `POST /api/train/start-tabular`, `POST /api/train/start-cnn`, `GET /api/xai/global-importance`, `GET /api/location/hotspots`, and `run.py --train` (which crashes).

---

## 9. Frontend/Backend Issues (`frontend/dist/index.html` vs `backend/main.py`)

| UI Feature / Tab | Backend Endpoint | Actual Status |
| :--- | :--- | :--- |
| Dashboard KPI Cards | `GET /api/dashboard/stats` | **Broken:** Reads `stats.severity_distribution.Minor` (undefined on Array); displays hardcoded `11,027 / 5,993 / 2,980` instead of `11,025 / 5,988 / 2,987`. |
| Data Preview Table | `GET /api/data/preview` | **Broken:** Reads `preview.records` instead of `preview.preview_records`; table stays blank/loading. |
| CSV Upload & Quality Report | `POST /api/data/upload` | **Missing in UI:** No upload control or missing/duplicate report display. |
| Exploratory Data Analysis (EDA) | `GET /api/eda/severity-by-feature` | **Missing in UI:** Endpoint never called; no EDA charts exist. |
| Model Training Controls | `POST /api/train/start-tabular`, `GET /api/train/status` | **Missing in UI:** No training UI or epoch progress view. |
| 4-Model Comparison Table | `GET /api/evaluate/four-models` | **Hardcoded & Wrong:** Never fetches API; displays wrong F1/weighted-F1 numbers; no confusion matrices or charts. |
| Severity Prediction Form | `POST /api/predict` | **Partial:** Works for inference, but hardcodes `day_of_week: "Sunday"` (`line 1140`) and omits `lanes`, `traffic_signal`, `temperature`. |
| SHAP Global Importance | `GET /api/xai/global-importance` | **Missing in UI:** Endpoint never called; no SHAP bar chart. |
| Road Hazard & Grad-CAM | `GET /api/image/samples`, `POST /api/image/classify-gradcam` | **Partial:** Grad-CAM works, but dropdown hardcodes wrong labels (`sample_id=0` is `Plain`, not `Pothole`) and has no file upload UI. |
| Location Hotspots | `GET /api/location/hotspots` | **Partial:** Shows `high_risk_corridors`, omits `city_hotspots`. |
| Academic Review / Math | `GET /api/docs/review1` | **Broken Math Rendering:** Raw LaTeX `\[ ... \]` and `$ ... $` displayed as plain text (no KaTeX/MathJax). |

---

## 10. Priority Order for Fixing the Project

1. **P0 — Verify & Replace/Document Authentic Datasets:**
   - Obtain a genuine, documented public road accident dataset with verified source URL, license, and real feature-target correlation, or explicitly document dataset provenance and limitations. Split tabular data into proper **Train / Validation / Test** (e.g., 70/15/15) so `X_test` is never touched during training.
2. **P0 — Fix `run.py` Retraining Bug & Training Pipeline:**
   - Fix `run.py:81` to load `df` before calling `train_all_tabular_models(df, ...)`. Save best validation checkpoint for `RoadHazardCNN` (`best_acc`).
3. **P1 — Fix Frontend-Backend Integration & Missing UI Modules:**
   - Either complete `frontend/src/components/*.jsx` and build with Vite, or fix `frontend/dist/index.html` to:
     - Read `stats.minor_count` / `preview.preview_records` dynamically.
     - Fetch `/api/evaluate/four-models` dynamically and render confusion matrices + accuracy/F1 charts.
     - Add CSV upload + data quality report, EDA charts, SHAP global importance chart, model training UI, and image file upload + dynamic `/api/image/samples` dropdown.
     - Render or remove raw LaTeX delimiters.
4. **P1 — Fix SHAP & Insights Integrity (`backend/explainability.py`, `backend/main.py`):**
   - Fix `"gradient boosting"` matching so `TreeExplainer` actually runs; implement `LinearExplainer` for Logistic Regression; pass `background_data` to `RoadSafeXAI` in `POST /api/predict`; replace hardcoded `/api/xai/prevention-insights` with real dataset-derived statistics.
5. **P2 — Expand Automated Tests (`tests/test_pipeline.py`):**
   - Add real HTTP route tests (using `httpx` + `TestClient` or live ASGI) covering CSV upload, EDA, global SHAP, and `run.py` CLI.
6. **P2 — Reconcile Documentation:**
   - Update `README.md`, `REVIEW_1_RUBRIC_DOCUMENTATION.md`, `FACULTY_REVIEW_PREPARATION.md`, and `SYSTEM_ARCHITECTURE_DIAGRAMS.md` so all feature counts (`32`), epoch counts (`8`), dataset provenance, and exact evaluation metrics match the verified code and saved outputs.
