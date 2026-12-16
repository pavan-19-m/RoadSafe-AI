# RoadSafe AI targeted Grad-CAM and individual damage release

## Baseline and preservation

This release uses RoadSafe-AI-Image-Repair.zip as its baseline. The archive builder verified that every pre-existing non-dist entry outside the exact source change list is byte-identical, including the 12 bundled model entries, checkpoints, datasets, and existing configuration. The project did not acquire a new dependency or database migration. No GitHub operation was performed. Preserve the live database and its storage locally when applying these files.

## Findings

The original scene checkpoint uses the training order Accident, Non_Accident, and its loader validates stored labels. The default explanation uses the highest-probability class. A forced target uses gradients for the selected class with unchanged classifier probabilities and prediction. The 58.82%, 77.62%, and 98.3% examples could not be rerun because the original image files were unavailable. The previous holdout investigation found 9 correct accident classifications of 13, and 12 correct non-accident classifications of 12. The previous candidate fine-tune eliminated those four misses but introduced four false positives, keeping accuracy at 84% and reducing balanced accuracy from 84.62% to 83.33%. No candidate was activated. The existing classifier's misses remain an unresolved generalization limitation on the available evidence.

The previous image repair reproduced a batch abort by injecting a TypeError on the seventh optional scene call. Earlier scene calls committed the shared session, leaving gallery entries when the request aborted. The repaired flow isolates optional analysis and returns successful damage estimates with per-image warnings. This release preserves that repair. The exact Windows exception cannot be identified from an internal-error screenshot. The original traceback and images were unavailable. Safe retry idempotency across resubmissions and the original Windows failure were not verified.

## Changed files

- `backend/app/services/damage_service.py` centralizes loading and metadata validation for the active damage checkpoint.
- `backend/app/api/v1/damage.py` uses that shared loader while retaining the 5–100 upload range, optional scene processing and batch response.
- `backend/app/api/v1/images.py` adds damage task metadata, accepts uploaded damage photos for individual analysis, and rejects out-of-range targets.
- `backend/app/services/image_service.py` runs the shared damage checkpoint with its existing preprocessing and persists artifacts through the existing gallery path.
- `frontend/src/pages/ImagesPage.tsx` adds the individual task, uses API class labels, and displays prediction, all class probabilities and the selected target probability. The existing experiment task selector retains its two options.
- `frontend/src/pages/GalleryPage.tsx` shows the target probability when recorded.
- `tests/test_upgrade.py` verifies the individual Severe explanation path, the genuine maximum-probability prediction, and invalid scene target rejection.
- Rebuilt `frontend/dist/` and included this verification report.

## Manual verification on Windows

Extract the ZIP, open the included project folder in VS Code, and keep existing local database and artifact storage when moving an active installation. Use the dependency setup in the included Targeted Verification report if you need to create a fresh environment. From PowerShell in the project directory, run `.\.venv\Scripts\python.exe run.py`.

In Accident Intelligence, choose Vehicle Damage Severity under individual analysis, upload a photo, and run with Predicted Class. Repeat with Explain Severe. The displayed classification and probabilities should match between runs, while the explanation target changes to Severe. Open Grad-CAM Studio and compare the matching filename, timestamp, task, model and explanation target. In batch Vehicle Damage Severity, upload seven images and compare the results with the optional scene and detection checkbox on and off. Review per-image warnings and retained damage estimates in either mode.

## Tests executed on this release

| Check | Result |
|---|---|
| Chromium against Uvicorn and rebuilt frontend | Selected individual damage, selected Explain Severe, loaded the actual overlay and found the persisted entry in the gallery. |
| Individual API using existing checkpoints | Bundled accident and non-accident examples, a road photo and a damage photo completed with the default and every available forced target. Predictions matched argmax, probabilities stayed identical across targets, detail metadata matched the response, and original, heatmap and overlay downloads were PNGs. The road photo in the Plain folder was predicted Pothole. This was an inference and artifact check, not a claim of road classification accuracy. |
| Actual batch damage without optional tasks | 5, 7, 10, 25, 50 and 100 images completed with expected counts using bundled photos. Large batches repeat sample images. |
| Actual batch with optional tasks | Seven images completed with the optional scene/COCO checkbox path enabled and disabled. Larger scene/COCO batches were not rerun. |
| Opt-in backend integration | `ROADSAFE_UPGRADE_TEST=1 python -m pytest -q tests/test_upgrade.py` returned **4 passed** in isolated storage and SQLite. Includes per-record local SHAP, ten-dataset HAKA fixture training, damage training/inference and the injected optional failure regression. |
| Backend regression subset | `python -m pytest -q -k 'not large_prediction_job_and_export and not image_structured_report_and_20plus_batch_experiment'` returned **28 passed**, 4 opt-in skips, 8 deselected. |
| Frontend | `npm --prefix frontend test` returned **4 passed**. `npm --prefix frontend run build` succeeded. |

The tests used Linux CPU and Chromium. Windows performance, exhaustive UI routes, full high-volume SHAP coverage and newly labelled independent scene evaluation were not verified.

The saved HAKA model completed CSV uploads of 2,000, 5,501, 8,000, 10,000 and 15,000 rows, plus one 10,000-row Excel upload. Exported row indices stayed in input order and all rows were predicted. The separately extracted final ZIP served the frontend, restored all 12 bundled models into a fresh test database, and returned an individual damage result with a forced Severe target.
