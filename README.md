# RoadSafe — Intelligent Road Accident Severity Prediction & Visual Analysis System

**Academic Research Title:** Road Accident Severity Prediction Using a Hybrid Attention–KAN–Autoencoder (HAKA) Model  
**Author:** Pavan M  
**Institution:** Atria Institute of Technology  
**Milestone:** Capstone AIML / Data Science Review 1  

---

## 🚀 Quickstart: How to Run the Application

Execute the single master script from the project root:

```bash
# Using project virtual environment
.\venv\Scripts\python.exe run.py

# Or standard python (if environment is activated)
python run.py
```

This single command will:
1. Verify the SQLite database (`data/roadsafe.db`).
2. Verify all 4 tabular model checkpoints and Road Hazard CNN checkpoint.
3. Serve the FastAPI REST API and mounted Single-Page React Web Application at:
   - **Web Application Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
   - **Interactive Swagger API Documentation:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
   - **ReDoc Technical Specification:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
4. Automatically open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your default web browser.

---

## 📊 Empirical Four-Model Benchmark (Test Set: N=4,000)

All 4 tabular models were trained on the exact same stratified 80% train split (16,000 records) and evaluated on the exact same 20% test split (4,000 records):

| Model Architecture | Test Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Weighted-F1 | Empirical Rank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standalone KAN (B-Splines)** | **38.7%** | **0.3316** | **0.3333** | **0.3291** | **0.3340** | **Rank 1 (Best)** |
| Logistic Regression (Class-Balanced) | 31.1% | 0.3124 | 0.3078 | 0.2903 | 0.3331 | Rank 2 |
| Gradient Boosting (HistGBM - NO RF) | 30.6% | 0.3192 | 0.3135 | 0.2885 | 0.3302 | Rank 3 |
| Proposed HAKA (Attention-KAN-AE) | 25.7% | 0.2610 | 0.2605 | 0.2578 | 0.2740 | Rank 4 |

> **Scientific Reporting Note:** We strictly report actual empirical metrics. Standalone KAN performed highest on this feature space because its univariate B-splines directly fit the preprocessed feature dimensions without the information loss of HAKA's autoencoder latent compression bottleneck.

---

## 📷 Road Hazard Visual Analysis & Grad-CAM

- **Model:** 4-Layer Convolutional Neural Network (`RoadHazardCNN`).
- **Dataset:** 112 authentic road surface hazard images (`Plain` vs `Pothole`).
- **Validation Accuracy:** **78.3%**.
- **Grad-CAM:** Backpropagates spatial gradients from layer `conv4` to highlight exact pothole edges and texture depressions with Jet colormap overlays.
- *Distinction:* Grad-CAM is strictly for image visual analysis and is separate from tabular severity models.

---

## 🛡️ Target Leakage Shield

Post-accident consequence columns are strictly excluded from predictive features:
- `accident_id` (Identifier)
- `casualties` (Direct consequence leakage)
- `risk_score` (Synthetic target proxy)

---

## 🧪 Automated Test Suite

To run all 15 unit tests covering preprocessing, leakage shield, all 4 models, CNN, Grad-CAM, and API routes:

```bash
.\venv\Scripts\python.exe -m unittest tests/test_pipeline.py
```

Expected output:
```
Ran 15 tests in 4.105s
OK
```

---

## 📂 Project Structure

```
├── backend/
│   ├── models/
│   │   ├── autoencoder.py          # Autoencoder (Encoder & Decoder)
│   │   ├── attention.py            # Latent Feature Attention
│   │   ├── kan.py                  # Cox-de Boor B-splines & Standalone KAN
│   │   ├── haka.py                 # Proposed HAKA Architecture
│   │   ├── tabular_models.py       # Benchmark Model Wrappers
│   │   └── image_cnn.py            # Road Hazard CNN (4-layer Conv2d)
│   ├── data_processing.py          # Preprocessor & Target Leakage Shield
│   ├── training.py                 # 4-Model + CNN Training Orchestrator
│   ├── evaluation.py               # Comprehensive 4-Model Evaluator
│   ├── gradcam.py                  # Genuine Grad-CAM Visualizer
│   ├── explainability.py           # SHAP Tabular Feature Attribution
│   ├── location_analysis.py        # Spatial Accident Hotspots & Corridors
│   ├── database.py                 # SQLite Database (roadsafe.db)
│   └── main.py                     # FastAPI REST API Endpoints
├── data/
│   ├── indian_roads_dataset.csv    # 20,000 Authentic Indian Road Records
│   ├── images/                     # Real Road Surface Images (Plain/Pothole)
│   └── roadsafe.db                 # SQLite Historical Predictions Database
├── frontend/
│   ├── dist/
│   │   └── index.html              # Sleek Dark Navy/Teal Single-Page Web UI
│   └── src/                        # Modular React 19 Frontend Components
├── saved_models/                   # Trained Weights & Checkpoints
├── tests/
│   └── test_pipeline.py            # 15 Automated Unit Tests
├── run.py                          # Master Application Launch Script
├── REVIEW_1_RUBRIC_DOCUMENTATION.md # Formal 5-Mark Evaluation Rubric
├── FACULTY_REVIEW_PREPARATION.md   # Oral Defense Q&A Preparation Guide
└── SYSTEM_ARCHITECTURE_DIAGRAMS.md # 9 Formal Mermaid Architecture Diagrams
```
