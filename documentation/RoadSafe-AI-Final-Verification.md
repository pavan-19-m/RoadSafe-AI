# RoadSafe AI corrective release verification

## Scope and base

Work began from the previously delivered RoadSafe-AI-Upgraded.zip. Its 256 files under data, saved_models and storage_objects matched byte for byte after verifying the release. Both SQLite databases, model checkpoints, existing images and existing stored records are included. The new workflows use existing job and model fields. No database schema migration is required, and no GitHub repository or external dataset was accessed. The existing COCO detector fetched its published model weights on first use in the test environment.

## Confirmed issues and corrections

| Issue | Confirmed cause | Correction |
| --- | --- | --- |
| A training request could reach an estimator with one severity class | Legacy single-source training bypassed the combined-source class check. The API queued jobs before testing three-class coverage and split feasibility. | The API now validates each mapped source, shared features and types, then checks the combined usable data and all three partitions before creating a job. Diagnostics retain source and split class counts. An eligible rare class can be represented in every partition using deterministic per-class allocation when standard stratification omits it. |
| Model Training and Registry appeared absent | The URLs mounted the same combined Models component, and both sidebar links were missing. | Dedicated training workspace and separate registry and comparison views. Training has dataset checkboxes, shared feature selection, independent evaluation, configurable training, curves, logs, cancellation and retry. Registry verification loads the real checkpoint and activation requires a successful check. |
| Interrupted SHAP jobs lacked recovery | Only a final JSON report was stored. | Save intermediate chunks with atomic local writes, mark local jobs interrupted on restart, and resume from persisted chunks. Batch results retain input hashes, stable row IDs and complete class-wise contributions. The settings UI controls checkpoint spacing. |
| Close-up vehicle damage could be suppressed | The damage route treated a Non-Accident output from the separate scene classifier as a mandatory gate. | Keep the scene result as context, return a visible-damage score and flag uncertainty. The original, heatmap and overlay now populate history. Invalid image bytes are rejected individually. |
| Image training accepted one archive with fixed hyperparameters | Upload and trainer interfaces were hardcoded to a single file, frozen backbone and fixed settings. | Accept a compatible set of ZIP files in one run and validate exact decoded duplicates across sources. Expose epochs, batch size, learning rate, patience and optional final-block fine-tuning. Preserve explicit splits when all uploads use the same split convention. |

The original failed file and configuration were unavailable. The reproduced condition was a CSV with every usable row labelled Fatal, which previously could reach a one-class estimator. The new API returned HTTP 422 before queueing. No synthetic examples are added to repair class coverage. The injury encoding remains Minor=0, Serious=1, Fatal=2.

The original production HAKA still uses the autoencoder, attention and two B-spline KAN layers. The ablation options use separate model types. A short optional HAKA search evaluates three learning rates on validation only and evaluates the selected full run on the held-out records. Focal loss and sampling are opt-in. Saved settings apply to new jobs only.

## Benchmark and explainability results

The benchmark used ten explicitly synthetic CSVs with different input column names, 600 combined training/validation/test records and an independent 60-row synthetic evaluation fixture. The fixture labels cycle to test mapping and pipeline behavior. The common internal holdout contained 90 rows.

| Model | Internal accuracy | Internal macro F1 | Independent fixture macro F1 |
| --- | ---: | ---: | ---: |
| HAKA | 0.2778 | 0.2224 | 0.2667 |
| Standalone KAN | 0.3667 | 0.3599 | 0.2667 |
| Logistic regression | 0.2444 | 0.2384 | 0.1667 |
| HistGradientBoosting | 0.1444 | 0.1407 | 0.1667 |
| Majority baseline | 0.3333 | 0.1667 | 0.1667 |

*(Note: Random Forest was removed from the required model comparison in the final release; the required tabular models are Logistic Regression, Gradient Boosting, Standalone KAN, and HAKA, alongside the Majority baseline.)*

The packaged historical HAKA v2 registry reports 54.17% accuracy and 0.2586 macro F1 on 3,000 held-out rows associated with the bundled Indian synthetic source. It is a stored result with a different dataset and split. A comparable before-and-after evaluation using the exact historical holdout was unavailable. The fixture results establish functionality and do not measure generalization or minority recall on real accidents.

The unlabelled two-feature fixture produced 100/100 predictions and genuine class-wise Kernel SHAP explanations in 1.504 seconds. The three-row labelled fixture took 0.069 seconds. Tests checked that probabilities sum to one, signed SHAP additivity residuals stay below 0.0001, source row IDs are stable and model/preprocessor hashes remain unchanged. The fixture includes duplicate feature vectors with different row IDs. A restart test reused persisted chunks and confirmed identical saved prediction IDs after resume. These times are from the Linux CPU test and depend on feature width, budget and duplicate rate.

The supplied Accident/Non-Accident and Plain/Pothole checkpoints both loaded. The existing scene and road analysis routes ran on bundled images. The new damage pipeline trained on two labelled synthetic ZIPs with 24 training and 6 validation images. It registered and activated a real test checkpoint, returned 1- and 10-image outputs with real Grad-CAM, and rejected corrupt input. The scene context was controlled in the damage fixture to exercise the Non-Accident route. Fixture damage weights are excluded from delivery. Real damage training, genuine vehicle-type coverage and real independent evaluation are pending manual data upload.

## Windows PowerShell and VS Code

Extract the final ZIP. In VS Code open the extracted folder containing run.py. Open a PowerShell terminal in that folder and execute:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
.\.venv\Scripts\python.exe run.py
```

Open [RoadSafe AI](http://127.0.0.1:8000) and use the existing project login. The frontend is compiled in the ZIP. On subsequent starts, use the two thread settings and the run.py command. See the README for reproducing the test suite with disposable databases and for setting upload limits.

1. In **Dataset Explorer**, choose labelled CSVs, check suggested target, confirm label semantics, and map common column names and units. Upload differing schemas individually so each has its own mapping.
2. In **Model Training**, select compatible datasets, review common features and choose HAKA, all five benchmarks (HAKA, Standalone KAN, Logistic Regression, Gradient Boosting, and Majority Baseline), or the ablation run. Choose a separate independent evaluation source when available. Start training. Inspect status, class counts and curves.
3. In **Model Registry**, verify and activate an evaluated version. To roll back, activate the earlier version. In **Model Comparison**, select the common run and check each evaluation's dataset and scope.
4. In **Accident Severity Prediction**, choose the intended version and select Batch CSV Prediction for an unseen CSV. Map the input, run prediction, click a row and choose the explained class. Use the CSV and JSON exports. **SHAP Explainability** also provides Global, Local and Batch views.
5. In **Accident Image Analysis**, select one or more labelled damage ZIPs, validate them, choose training settings and train. Activate the evaluated version and upload one to ten unseen images. Review the separate scene context and Grad-CAM results.
6. Stop the application before taking or restoring a backup. Keep the SQLite databases together with storage_objects and saved_models. Restore the matching prior ZIP into a separate folder for a full rollback.

## Remaining limitations

- Real independent CSV benchmarks, probability calibration, and real image training and evaluation require the user's labelled data. The real Windows browser and 16 GB machine were not available for end-to-end verification. The reported local image error could not be reproduced with the supplied checkpoint.
- Category-value mapping still uses optional expert JSON. Dataset bulk upload applies a shared profile to files in that selection. Differing schemas use individual profiles. Automatic semantic equivalence and complete dataset-level compatibility explanations remain incomplete.
- Bulk CSV inference still materializes results and uses frontend pagination. Chunk resumption is supported in the local single-process deployment, but simultaneous API workers, abrupt interruption inside a chunk, retries of individual failed attributions, and peak memory on the configured size limits are unverified. A resumed chunk boundary can leave older prediction rows from partially processed chunks in history.
- Local SHAP shows recent persisted predictions and technical values, and the batch view gives class selection and a signed cumulative chart. A full saved-experiment picker, interactive per-record global contribution plots, and a reliable workload ETA remain incomplete.
- ZIP validation checks decoded duplicates and safely bounds the compressed and expanded size. It does not establish same-crash grouping, perceptual duplicates, relevance of every photograph, or calibrated damage uncertainty. The UI groups the vision workflows on the existing Accident Image Analysis page. Fully independent navigation for all five vision areas remains incomplete.
- The overview, research pages, experiment drill-down and administration retain their prior behavior with additive corrections. Full browser interaction coverage, multi-process scheduling, resource stress testing, and every acceptance-checklist combination were not executed.

## Changed source and documentation files

- `backend/app/api/v1/damage.py`
- `backend/app/api/v1/datasets.py`
- `backend/app/api/v1/images.py`
- `backend/app/api/v1/models.py`
- `backend/app/api/v1/predictions.py`
- `backend/app/api/v1/training.py`
- `backend/app/core/config.py`
- `backend/app/main.py`
- `backend/app/ml/damage_archive.py`
- `backend/app/ml/damage_cnn.py`
- `backend/app/ml/evaluator.py`
- `backend/app/ml/haka.py`
- `backend/app/ml/preprocessing.py`
- `backend/app/ml/schema_mapping.py`
- `backend/app/ml/shap_explainer.py`
- `backend/app/ml/trainer.py`
- `backend/app/schemas/__init__.py`
- `backend/app/services/damage_service.py`
- `backend/app/services/experiment_settings.py`
- `backend/app/services/model_service.py`
- `backend/app/services/shap_reasoning_service.py`
- `backend/app/services/training_service.py`
- `backend/app/storage/local.py`
- `backend/database.py`
- `frontend/src/App.tsx`
- `frontend/src/components/BatchPrediction.tsx`
- `frontend/src/components/CsvMappingFields.tsx`
- `frontend/src/components/DamageSeverity.tsx`
- `frontend/src/components/Layout.tsx`
- `frontend/src/pages/DatasetsPage.tsx`
- `frontend/src/pages/ExperimentsPage.tsx`
- `frontend/src/pages/ExplainabilityPage.tsx`
- `frontend/src/pages/GalleryPage.tsx`
- `frontend/src/pages/ModelsPage.tsx`
- `frontend/src/pages/SettingsPage.tsx`
- `frontend/src/pages/TrainingPage.tsx`
- `tests/test_upgrade.py`
- `documentation/RoadSafe-AI-Final-Verification.md`
- `README.md` and `CHANGELOG.md`

## Executed test summary

- Full backend regression rerun: **27 passed** in 118.04 seconds on the packaged database and artifact copies. This includes the 20-plus-image scene integration test. An earlier run exposed one introduced image prediction error from a renamed variable. The corrected path passed on rerun.
- Production frontend build passed. Frontend test: **1 passed**. Vite emitted a large bundle warning and jsdom reported its usual unavailable WebGL canvas context.
- Focused checks passed for 14 SPA HTTP routes, both existing vision checkpoint loads, actual road inference, the CSV inspection API, validation-only HAKA tuning and checkpoint reload, focal loss and three independent ablation fits, balanced sampling, and imbalanced split coverage. Route smoke tests verify HTTP delivery and do not represent all browser interactions.
- The benchmark, restart-recovery, authentication, validation and image fixture tests ran on Linux with Python 3.12, CPU PyTorch 2.8, two compute threads, and a disposable SQLite configuration. Legacy scikit-learn artifact version warnings remain in this environment. The Windows commands target the packaged requirements.
