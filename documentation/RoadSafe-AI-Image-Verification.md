# RoadSafe-AI image analysis verification

## Findings

The three screenshots show a seven-file Estimate Damage request with scene and object detection enabled, the individual result at 77.62% Non_Accident, and persisted gallery entries including Severe damage at 74.8% and Non_Accident scene at 82.2% for accident_11.jpg. Screenshots provide displayed outputs. The original picture files and Windows server traceback were not available during these tests.

The prior batch route called the scene service before producing damage results. That service committed the shared database session during each image, which could persist earlier damage rows while an unhandled exception later aborted the whole HTTP request. The demonstrated reproduction injected a `TypeError: Injected optional-scene failure on seventh image` in that optional service. The prior ZIP left five damage rows and the request raised. The patched route returned HTTP 200, all seven damage results, seven analysis IDs and a warning on the affected scene. The injected exception is a confirmed failure mode, and the original Windows exception remains undetermined.

The repair keeps the existing trained damage model, preprocessing and Grad-CAM. Damage prediction and persistence run first. Optional analysis is isolated by a database savepoint and logs the traceback on failure. COCO failures are reported separately, and nonfinite COCO scores and boxes are filtered. Results and heatmaps stay linked by analysis ID. The frontend displays status, confidence, class probabilities, optional results and warnings. The analysis API and gallery return the registered model name, task and version. No historical rows or model files were rewritten.

## Scene classifier experiment

The active scene checkpoint independently classified 9 of 13 accident images and all 12 non-accident images in its bundled holdout. A targeted six-epoch fine-tune starting from v1 updated only layer4 and the classifier head, with validation-based checkpoint selection. The 84 training, 11 validation and 25 test images had no byte-identical train/validation overlap with the test set. The selected candidate detected all 13 accident images but misclassified four non-accident images. Both models achieved 84% accuracy. Balanced accuracy fell from 84.62% to 83.33%.

The candidate was not shipped or registered because it traded four misses for four false positives without improving aggregate holdout performance. The active v1 and its historical explanations remain intact. The test did not establish independent performance on the user's images or on a new external collection. Grad-CAM continues to explain the selected model class using its genuine gradients.

## Modified files relative to the previous delivered ZIP

- `backend/app/api/v1/damage.py`
- `backend/app/api/v1/images.py`
- `backend/app/ml/object_detector.py`
- `backend/app/services/image_service.py`
- `frontend/src/components/DamageSeverity.tsx`
- `frontend/src/pages/GalleryPage.tsx`
- `frontend/src/pages/ImagesPage.tsx`
- `tests/test_upgrade.py`
- Rebuilt `frontend/dist/`

The archive build verified the original bundled checkpoints and datasets byte for byte. The test runtime restored all 12 bundled model entries. Batch prediction, SHAP, simulator and training source outside the listed files were carried forward from the previous delivery. No repository push or merge was performed.

## Tests executed

- Actual damage HTTP response checks with the bundled checkpoint for 5, 7, 10, 25, 50 and 100 files with optional scene and COCO disabled. Every request completed with the requested count, class probabilities and a retrievable overlay. Larger counts reused bundled photos.
- Prior ZIP and patched route under the same seven-image injected optional failure. Before, the request raised with partial saved damage. After, all seven estimates returned with HTTP 200.
- Opt-in upgrade suite, `ROADSAFE_UPGRADE_TEST=1 python -m pytest -q tests/test_upgrade.py` with isolated SQLite and storage. Four passed, including the mixed failure regression and gallery metadata comparison.
- Real Chromium against the rebuilt dashboard and Uvicorn. Uploaded seven bundled photos with the scene/COCO option off, then seven with it on. Both POSTs returned 200. The page displayed seven estimates, confidence and Grad-CAM targets, and loaded the original, heatmap and overlay assets. The enabled run used the existing TorchVision COCO weight loader.
- Actual single-image analysis for one bundled accident and one bundled non-accident example. The API and gallery agreed on model name/version, task, class, Grad-CAM target and confidence. Predictions were Accident at 96.26% and Non_Accident at 100%, respectively. These examples are separate from the user's screenshots.
- `npm --prefix frontend test` passed four tests. `npm --prefix frontend run build` rebuilt the production UI.

The 25–100 image tests used the damage-only option. Windows performance, the exact seven original files, and a fresh independent scene evaluation set were unavailable.

## Run on Windows

Extract the ZIP and open the included project folder containing `run.py` in PowerShell. Use an existing compatible project environment or follow the dependency installation commands in the included Targeted Verification report, then run:

```powershell
.\.venv\Scripts\python.exe run.py
```

Keep the existing live database and storage when migrating a working installation. This ZIP contains the portable project snapshot and a rebuilt frontend.
