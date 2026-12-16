# RoadSafe-AI targeted repair

The supplied branch ZIP is the baseline. The previously delivered ZIP was compared against it and against the tested source. No Git push, merge, training of distributed checkpoints, or replacement of live databases was performed.

## Root causes and changes

- The previous packaging script omitted `backend/app/services/model_service.py`. The background batch worker passed a third argument to the old two-argument helper in the ZIP. The corrected package checks the ZIP entries against the edited source to catch this mismatch.
- The supplied synthetic prediction file uses `Yes` and `No` for `traffic_signal`. The bundled HAKA pipeline expects a numeric binary flag. The compatibility adapter handles conventional binary strings on the three named binary fields while preserving strict numeric checks on other predictors.
- CSV and the first worksheet of an XLSX workbook share the existing model, mapping and preprocessing pipeline. Excel is normalized to CSV at upload. Excel inference lineage hashes the normalized worksheet. The configurable default row limit remains 50,000. No inference path fits a new model.
- The reported generic Estimate Damage HTTP 500 was not reproduced with the bundled checkpoint and local fixture images. The user's exact ten images and Windows traceback were unavailable. The request now accepts 5–100 files and processes them sequentially, stores Grad-CAM artifacts, and reports supported decode or inference errors by file. The UI reads stored images on demand instead of sending 300 PNGs inline for a 100-photo request. Accident scene and object detection are enabled by default and can be skipped independently of damage estimation for a faster large batch.
- The Accident Scene CNN is distinct from the damage classifier. Preprocessing and class mapping were checked. The shipped scene classifier can still misclassify a crash. No class label was flipped and no heatmap was substituted. A corrected checkpoint requires evaluation with additional labelled independent data and the actual reported photo. Historical outputs and checkpoints remain intact.
- The simulator's visible yellow warning was replaced with a neutral note below results. The existing model-aware inputs and comparison logic are retained. The damage views use matched image sizes with preserved aspect ratios.

## Files changed from the working reference

| File | Purpose |
|---|---|
| `backend/app/api/v1/predictions.py`, `backend/app/core/config.py`, `backend/app/services/model_service.py` | Repair packaged caller/helper mismatch, maintain large-job capacity and CSV flow, normalize XLSX and binary inputs. |
| `backend/app/api/v1/damage.py` | Widen upload range, preserve damage inference, support optional scene/COCO and compact responses with per-image errors. |
| `backend/app/api/v1/images.py`, `backend/app/ml/gradcam.py`, `backend/app/services/image_service.py`, `backend/app/security/upload_security.py` | Retain targeted orientation, model identity, class-order and heatmap checks. |
| `frontend/src/pages/BatchPredictionPage.tsx`, `frontend/src/components/DamageSeverity.tsx`, `frontend/src/pages/ImagesPage.tsx`, `frontend/src/pages/SimulatorPage.tsx` | Batch upload, damage result display, image alignment and simulator note. |
| `requirements.txt` | Add pinned openpyxl for XLSX. |
| `tests/test_v2_backend.py`, `tests/test_upgrade.py`, `frontend/src/test/BatchPredictionPage.test.tsx` | Extend regression coverage. |
| `frontend/dist/` | Rebuilt production frontend. |

## Runtime and Windows commands

All 12 bundled registry entries restored in isolated development databases. The build script byte-checks the restored runtime assets, image and tabular datasets and all bundled checkpoints against the supplied ZIP. Existing live records remain in your installation's data and storage directories. Back them up before applying the update.

From PowerShell in the extracted folder containing `run.py`:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
.\.venv\Scripts\python.exe run.py
```

Use the URL printed by the runner. Windows execution and 16 GB peak-memory measurements were outside this test environment. The bundle includes the production frontend, with optional rebuild through `npm --prefix frontend ci` and `npm --prefix frontend run build`.

## Executed verification

Linux CPU, Python 3.12, Torch 2.8 CPU, scikit-learn 1.9.1 for the bundled HAKA run, and Node 24. These are test runtime versions. The original Windows dependency pins were preserved except for the Excel reader. A regular Uvicorn start from the extracted repair ZIP served /health, the dashboard, and its production JavaScript. Restarting on the repaired copy's existing test database preserved the restored registry. The wrapped smoke test ran against the extracted ZIP and verified the registry, actual HAKA scenario probabilities, 2,000 predicted rows and current/gallery consistency on two sample images.

| Test command | Result |
|---|---|
| `python -m pytest -q tests/test_v2_backend.py -k large_prediction_job_and_export` | 7 passed, 14 deselected, 13 warnings in 294.28s (0:04:54) |
| `python -m pytest -q -k "not large_prediction_job_and_export"` | 29 passed, 4 skipped, 7 deselected, 3 warnings in 214.95s (0:03:34) |
| `ROADSAFE_UPGRADE_TEST=1 python -m pytest -q tests/test_upgrade.py` | 4 passed, 5 warnings in 39.65s |
| `npm --prefix frontend test` | Tests  4 passed (4) |
| `npm --prefix frontend run build` | ✓ built in 12.15s |

The CSV regression suite verified row IDs, pagination, export, and probability totals. Its 5,001-row fixture included one intentionally rejected row. The separate opt-in suite verified local SHAP for 103 unseen rows, retained HAKA training with ten fixture datasets and exercised image damage training and inference. Fixture training was confined to isolated test databases and storage. Full large-batch SHAP coverage and simulator comparative SHAP were not completed.

The following HAKA tests used the bundled active checkpoint. Inputs came from the supplied 5,501-row synthetic CSV with ordered subsets or concatenation for size testing. The user's original 2,000-row file was unavailable. The results below are complete successful prediction counts verified against the exports.

| Format | Predicted rows | Seconds |
|---|---:|---:|
| CSV | 2000 | 10.18 |
| CSV | 5501 | 34.82 |
| CSV | 8000 | 45.58 |
| CSV | 10000 | 57.08 |
| CSV | 15000 | 84.92 |
| XLSX | 10000 | 60.29 |

### Vehicle damage and Accident Scene CNN

Damage tests used the bundled active checkpoint, repeat uploads of project photos to reach the larger counts, and real gradients. COCO used the existing TorchVision weights, fetched by the existing loader in this clean environment. No external dataset was downloaded. Each completed upload returned one Minor/Moderate/Severe estimate with probabilities per photo and a retrievable PNG overlay. The hashes for the first tested overlay agreed across modes.

| Checks enabled | Completed image counts |
|---|---|
| Damage, scene and object detection | 10 (97.89 s), 5 (37.04 s), 15 (115.32 s) |
| Damage and Grad-CAM | 10 (6.09 s), 5 (3.1 s), 15 (9.87 s), 25 (13.14 s), 50 (29.61 s), 100 (48.68 s) |

The exact original ten photos and Windows exception traceback were unavailable. The batch view shows a running state and displays per-image results when the response completes. Numerical per-image progress during the request is not implemented. Browser responsiveness, Windows memory use and every historical dashboard route were not independently verified.

The bundled 25-image Accident Scene holdout produced 84% accuracy with confusion matrix `[[9, 4], [0, 12]]` in Accident, Non_Accident order. Accident recall was 69.2%. The four misses show the model generalization issue remains. Retesting the exact photo requires its original bytes. Improving that model needs independent labelled crash and non-crash data and a separately evaluated checkpoint. The package preserves the existing version.
