# Upgrade audit and implementation plan

The active app is React/TypeScript and FastAPI, with SQLite and local object storage in the supplied archive. Startup creates absent tables and seeds users, while training is invoked separately. The input contains 3 users, 1 dataset registry entry, 2 training jobs, 8 models and 4 predictions. There are 232 source images and no persisted image analysis records in the supplied database.

The implementation extends the existing model, prediction, training and image APIs and their dashboard pages. Model and job metadata use existing JSON fields, with no destructive schema migration. The original uploaded ZIP is an independent backup. Baseline backend test invocation was blocked by missing pytest in the initial runtime.

## Delivered architecture

HAKA retains the original encoder, decoder, latent feature attention and two B-spline KAN layers. For processed input x, the encoder produces z and the decoder reconstructs x. Attention forms A = softmax(QKᵀ/√8) and combines a projection of AV with sigmoid gate weights on z, followed by a residual and layer normalization. Every KAN layer combines a base branch with learned B-spline coefficients. The classifier minimizes weighted or unweighted cross-entropy plus λ times reconstruction MSE. Checkpoint selection uses validation macro F1 with validation loss as a tie-breaker.

New tabular runs record source hashes, mapping profiles, dataset version IDs, fit parameters, class counts and split fingerprints. Mapped runs remove exact duplicate labelled feature rows and group identical predictor rows when splitting. The user can select an independent source with compatible labels and inputs. Exact mapped row overlap with that source is rejected. Same-accident identity cannot be verified without event provenance. The inference pipeline uses the selected frozen preprocessing bundle and preserves duplicate unseen rows under distinct row IDs.

Local SHAP uses a probability-space KernelExplainer and up to 12 frozen training background rows. Each batch job reuses one explainer and a bounded cache of identical transformed vectors. Signed output is grouped to raw features, with full encoded attributions retained. Each class reports its own base value, probability and additivity residual. A sampled coalition budget makes these approximate Shapley values. Grouping encoded features preserves their signed sum, and correlated features and one-hot perturbations affect interpretation. Dataset-level summaries aggregate every successfully explained row. The separate Global SHAP page still uses its documented sampled scope.

The additional visual damage model is a single ResNet18 with a frozen transfer backbone and a trained classification head. The application stores the class order, the preprocessing recipe, the development split inventory and the source ZIP hash. Validation-selected checkpoints start inactive. The model applies to the vehicle types represented by the supplied labels and images. The existing scene classifier, road surface classifier and COCO object detector remain separate. Grad-CAM differentiates the selected score at the saved model's convolutional target layer.

## Model cards and results

| Model or reference | Evaluation scope | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Historical HAKA documentation | Addis Ababa, 1,848 held-out rows | 0.8247 | 0.3556 |
| Bundled active HAKA v2 before upgrade | Indian synthetic registry source, 3,000 stored test rows | 0.5417 | 0.2586 |
| New HAKA fixture | 18 internal holdout rows across two synthetic sources, two epochs | 0.2222 | 0.1212 |
| New majority fixture | Same 18 held-out rows | 0.3333 | 0.1667 |
| New random forest fixture | Same 18 held-out rows | 0.0000 | 0.0000 |
| Restored Accident/Non-Accident ResNet18 | 25 held-out bundled source images, three epochs | 0.8400 | 0.8377 |
| Vehicle Damage ResNet18 | Awaiting the user's real labelled archive | Pending | Pending |

The HAKA fixture deliberately cycles labels and is a pipeline check. Its internal confusion matrix in Minor, Serious, Fatal order was `[[0,6,0],[0,4,2],[0,6,0]]`. All three tested algorithms scored 0.1667 macro F1 on a third synthetic source with 60 rows. Real external evaluation is pending. The accident scene confusion matrix in Accident, Non_Accident order was `[[9,4],[0,12]]`. The scene result measures classification on the bundled small corpus. Capture conditions, event grouping and broader generalization are unverified.

## Verification and limits

- The original ZIP stayed intact. SHA-256 matched for all 234 original source data files, all seven legacy saved-model files and all 11 original object-storage files. All original SQLite rows matched. The delivered database integrity check returned `ok`. Two image registrations were added, one for the existing legacy road artifact and one for the newly restored scene classifier. No fixture checkpoints or fixture images are included.
- On Linux with two compute threads, 100/100 unlabelled fixture rows received class-wise SHAP in 1.053 seconds in a two-feature benchmark that included duplicates. A three-row labelled run took 0.046 seconds. Tests checked exact model and preprocessor artifact hashes, probabilities summing to one, additivity within 0.0001 and stable source row IDs. This timing does not predict runtime for larger schemas.
- The damage workflow was tested with class folders and explicit development folders, traversal rejection, role enforcement, manual queueing, a one-epoch fixture run, checkpoint reload and genuine Grad-CAM. Single and 10-image damage API calls used the trained fixture checkpoint with the separate scene gate stubbed to a positive result. The existing image tests separately use the actual scene classifier and detector.
- New batch jobs retain final output and failure/cancellation status. Local thread jobs do not automatically resume after a process restart. SHAP cache scope is a running batch. Image near-duplicate and same-event checks require curator review, and there is no validated uncertainty threshold for the real damage data. The app labels scores as uncalibrated and suppresses damage output when the independent scene model predicts Non_Accident.
- The upload screens support explicit JSON mapping. A shared canonical ontology, persistent resumable intermediate SHAP results, calibration, tuning, focal loss and attention/reconstruction ablations remain outside the verified build. Real evaluation requires manual uploads with compatible label definitions and an independent source. Real damage evaluation requires your labelled ZIP and independent demonstration images.
- Frontend build succeeded with Vite's existing large-chunk warning. The existing frontend test passed (1 test) with jsdom WebGL warnings. The backend verification environment used Python 3.12 and the available CPU build of Torch 2.8. The shipped dependency lock remains from the Windows project. The Linux scikit-learn 1.8 environment emits compatibility warnings for existing pickles produced by scikit-learn 1.9.1.
- An empty scratch database baseline produced 21 passing and two failing existing tests that require trained scene and logistic regression model rows. The release verification uses a copy of the delivered database and storage, as documented in README.

## Changed areas

Backend route and service changes are under `backend/app/api/v1/` and `backend/app/services/`. Training, mapping, SHAP and vision code lives under `backend/app/ml/`. Dashboard changes are in `frontend/src/pages/` and `frontend/src/components/`. Regression coverage is in `tests/test_upgrade.py`. There is no database schema change. Copy the SQLite file and object storage together for a full rollback.

The full seeded release suite passed all 26 backend tests in 88.36 seconds, including the existing 20-plus-image accident analysis integration test. A later targeted run passed 10 tests after the grouped-split and report export changes. The known legacy synthetic dataset is classified by its exact stored SHA-256 even though its original registry flag was unset. Existing database rows were preserved.
