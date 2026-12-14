# RoadSafe AI -- Intelligent Road Accident Severity Prediction and Visual Analysis System

**Research Title:** Road Accident Severity Prediction Using a Hybrid Attention-KAN-Autoencoder (HAKA) Model  
**Disclaimer:** RoadSafe AI is an academic research and decision-support prototype. It does not prevent accidents, replace emergency services, or guarantee real-world outcome accuracy.

---

## Architecture Overview

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, React Router, TanStack Query, Recharts, Lucide Icons (`frontend/`)
- **Backend API:** FastAPI `/api/v1`, SQLAlchemy 2.0 ORM, Alembic migrations, Argon2 + JWT + CSRF RBAC, Redis rate limiting, Prometheus metrics (`backend/app/`)
- **Background Worker:** Celery + Redis (`backend/app/tasks/`)
- **Object Storage:** S3/MinIO + Local storage adapter (`backend/app/storage/`)
- **Tabular ML:** Logistic Regression, HistGradientBoostingClassifier, Standalone KAN (Cox-de Boor B-splines), Proposed HAKA (`backend/app/ml/`)
- **Explainability & Vision:** SHAP (`LinearExplainer`, `TreeExplainer`, `KernelExplainer`) + `RoadHazardCNN` with genuine `GradCAM` on `conv4`

---

## Historical Addis Ababa Reference (Held-Out Test Set, N = 1,848)

The table is the project’s documented reference. It is separate from the bundled database’s active synthetic-data registry.

Dataset: Addis Ababa Road Traffic Accident Dataset (`data/rta_dataset_raw.csv`, 12,316 records, stratified 70/15/15 split).

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| Gradient Boosting (HistGBM) | 0.6310 | 0.3849 | 0.6878 |
| Standalone KAN | 0.8306 | 0.3616 | 0.7920 |
| Proposed HAKA | 0.8247 | 0.3556 | 0.7823 |
| Logistic Regression | 0.4886 | 0.3172 | 0.5822 |

Historical road hazard reference (`Plain` vs `Pothole`, 112 images, 70/15/15 split, N_test = 17):
- Test Accuracy: **0.8824 (88.24%)**, Macro-F1: **0.8786**.

---

## Start on Windows PowerShell

Extract the ZIP and open PowerShell in the folder that contains `run.py`. These commands use the CPU builds from the PyTorch package index and the existing Node lockfile. A compiled frontend is already included.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
.\.venv\Scripts\python.exe run.py
```

Open [RoadSafe AI](http://127.0.0.1:8000) or [API documentation](http://127.0.0.1:8000/docs). Sign in with the existing project account. The local development accounts are defined in `backend/app/main.py`. Use the project only on localhost with the demonstration credentials. To configure a private signing key on your machine, set `SECRET_KEY` in a private `.env` before running. The ZIP contains no private environment file.

Use the following commands from the extracted project folder when rebuilding the frontend.

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend test
```

TorchVision downloads its COCO detector weights on first use when they are absent from the local Torch cache. The restored accident scene checkpoint is bundled and can also initialize damage training. Without that checkpoint, damage training uses the official ImageNet ResNet18 weights. Both original image analysis modes remain available in Image Analysis.

## Labelled CSV training and unseen prediction

1. Open **Datasets**. Upload a labelled CSV or delimited TXT. Record the source type and licence. Review the suggested target and feature columns, then use the controls to map aliases, label codes and unit conversions. Optional expert JSON supports category transformations. Multiple files in one selection share the same mapping. Set the source injury target and confirm that the label definitions match Minor, Serious and Fatal injury. A custom injury label such as `1` must be mapped explicitly to its documented class.
2. To combine sources, give equivalent inputs the same names and units in every upload. For example, use `{"speed_mph":"speed_kmh"}` under aliases and `{"speed_kmh":1.609344}` under multipliers. Repeat the upload with a new name to retain a revised mapping while preserving the prior version. The original file remains downloadable.
3. Open **Model Training** as an administrator. Select datasets with the checkboxes and review the suggested shared predictors. Select an independently sourced labelled dataset for external evaluation if available. Choose HAKA for an independent run, all five benchmarks (HAKA, Standalone KAN, Logistic Regression, Gradient Boosting, and Majority Baseline) for a common-split comparison, or HAKA and three ablations. Click Start training. Keep IDs, injuries, fatalities, casualty counts and post-outcome data out of the predictors.
4. Inspect the job, class counts, curves and logs on Model Training. Open Model Registry, verify the checkpoint, and activate the version you want to use. Model Comparison shows common-split benchmarks. To roll back, activate the earlier version of that model type. Checkpoint files stay available across activations.
5. Open **Prediction**, choose a version, and select **Single Prediction** or **Batch CSV Prediction**. For batch inference select a labelled or unlabelled CSV and map it to the chosen schema if needed. The batch view shows progress, row status, probabilities, signed SHAP for each class and dataset summaries. Export CSV or complete JSON. Labelled rows add evaluation metrics. Synthetic tests and examples are separate from real-source evaluation.

Use **SHAP Explainability → Global** for sampled importance, **Local** for saved individual predictions, and **Batch** for full-row explanations. In **Experiment History**, use **Resume SHAP batch** after a cancelled, failed, or interrupted batch. Completed chunks are reused.

## Vehicle damage training and unseen images

1. Prepare one or more labelled ZIPs with a consistent split structure with `Minor/`, `Moderate/`, and `Severe/`, or place those classes under both `Training/` and `Validation/`. The validator also recognizes `train`, `val`, and `valid` and accepts a wrapping folder. A class-only ZIP needs at least five different images in each class. JPEG, PNG, and WebP are supported. Include multiple vehicle types when you have trustworthy labels. Keep all views of the same crash in a single split and retain independent demonstration photos outside the ZIP.
2. As an administrator, open **Image Analysis → Vehicle Damage Severity**. Select the ZIPs together, validate the combined pool, and review the class counts. Use **Train Severity Model** to start a run and check its validation result. Activate an evaluated version.
3. Upload one to ten unseen images under **Unseen images** and select **Estimate Damage**. Check the separate accident-scene result, probabilities, original image, and Grad-CAM heatmap and overlay. The scene result supplies context and does not suppress the damage score for close-ups. Use the class labels only for visible damage. Scores are uncalibrated and a photograph cannot establish human injury or fatality.

## Backend tests against a database copy

```powershell
$qaPath = Join-Path (Get-Location) ("qa-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $qaPath | Out-Null
Copy-Item .\data\roadsafe_v2.db (Join-Path $qaPath "roadsafe_v2.db")
Copy-Item .\storage_objects (Join-Path $qaPath "objects") -Recurse
$env:DATABASE_URL = "sqlite:///" + ((Join-Path $qaPath "roadsafe_v2.db") -replace '\\','/')
$env:LOCAL_STORAGE_DIR = Join-Path $qaPath "objects"
$env:ROADSAFE_LEGACY_DB_PATH = Join-Path $qaPath "legacy-test.db"
$env:ROADSAFE_UPGRADE_TEST = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
.\.venv\Scripts\python.exe -m pytest -q -s
Remove-Item Env:DATABASE_URL, Env:LOCAL_STORAGE_DIR, Env:ROADSAFE_LEGACY_DB_PATH, Env:ROADSAFE_UPGRADE_TEST
```

## Upload limits

The local configuration defaults to 50 MB per CSV file (`MAX_UPLOAD_SIZE_MB=50`), 250,000 rows (`MAX_DATASET_ROWS=250000`), 5,000 columns (`MAX_DATASET_COLUMNS=5000`), and 64 MB total per damage dataset upload (`MAX_DAMAGE_ARCHIVE_MB=64`). All nine bundled tabular datasets (`indian_roads_dataset_utf8.csv` and `Bengaluru_SYNTHETIC_Training_01..08.csv`) are synthetic and labelled accordingly. For larger uploads, set these variables before running `run.py`, using sizes appropriate for your machine. Image size and ZIP expansion checks still apply.

```powershell
$env:MAX_UPLOAD_SIZE_MB = "80"
$env:MAX_DATASET_ROWS = "250000"
$env:MAX_DATASET_COLUMNS = "5000"
$env:MAX_DAMAGE_ARCHIVE_MB = "96"
```

## Backup and rollback

Stop the application before copying `data/roadsafe_v2.db` and `storage_objects/` together. The prior upgraded database already contains the two original vision model registrations. This corrective release preserves its database and storage byte for byte. It stores new run settings and lineage using the existing schema, so no ALTER or destructive migration is required. For a per-model rollback, activate the earlier registered version. For a full rollback, restore the matching database and object-storage snapshot into a separate extraction of the original ZIP.

See [final verification report](documentation/RoadSafe-AI-Final-Verification.md) and [prior upgrade history](documentation/UPGRADE_REPORT.md) and the [changelog](CHANGELOG.md).

## Documentation Index
- [Rebuild Audit](documentation/REBUILD_AUDIT.md)
- [Architecture](documentation/architecture.md)
- [System Design](documentation/system_design.md)
- [Dataset Documentation](documentation/dataset_documentation.md)
- [Model Evaluation](documentation/model_evaluation.md)
- [Security](documentation/security.md)
- [Deployment](documentation/deployment.md)
