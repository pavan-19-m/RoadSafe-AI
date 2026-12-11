# RoadSafe AI changes

## Corrective release

- Added separate Model Training, Model Registry and Model Comparison routes.
- Added pre-queue label and split validation, train/validation/test class counts, and common predictors for compatible CSVs.
- Added focal loss, balanced sampling, HAKA ablations and validation-only learning-rate search.
- Added upload inspection, mapping controls, checkpoint compatibility verification, class-wise SHAP summaries and resumable batches.
- Added multi-ZIP image training controls, independent close-up damage scoring, and damage Grad-CAM history.

## Previous upgrade

- Added mapped CSV uploads and multi-source HAKA and benchmark training. An independent mapped source can be selected for external evaluation.
- Added explicit model activation and rollback, model-aware manual prediction, and background CSV inference with persisted all-row results.
- Added probability-space class-wise Kernel SHAP with signed grouped attributions, additivity checks, explanations and downloadable results.
- Added a separate multi-vehicle ResNet18 visible-damage workflow and training on admin-supplied ZIPs.
- Registered the bundled legacy road checkpoint and trained the missing accident scene checkpoint on the original bundled images. Existing trained tabular files and dataset records were retained.
- Persisted administrator experiment defaults and expanded experiment history and evaluation provenance.
