# RoadSafe AI — Technical Debt Register

**Last Updated:** 2026-12-11

| ID | Category | Location | Description | Risk / Impact | Remediation Plan |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TD-01 | Legacy Coexistence | `backend/main.py`, `backend/models/`, `tests/test_pipeline.py` | Legacy v1 flat modules remain alongside `backend/app/` for backward compatibility with `test_pipeline.py`. | Medium — increases maintenance surface and can confuse contributors. | Deprecate `backend/main.py` once all v1 tests are ported to `backend/app/`. |
| TD-02 | Tracked Build Artifacts | `frontend/dist/` | Compiled Vite bundle is tracked in Git so `python run.py` works out-of-the-box without Node. | Low — noisy diffs on every frontend rebuild. | Keep for academic turnkey demo; document regeneration via `npm run build`. |
| TD-03 | Synthetic Dataset on Disk | `data/indian_roads_dataset.csv` | Unverified synthetic CSV remains in `data/` for legacy tests, while v2 uses `data/rta_dataset_raw.csv`. | Low — risk of misusing synthetic data if selected manually. | Clearly label synthetic datasets (`is_synthetic=True`) in UI and docs. |
| TD-04 | CPU Inference Latency | `backend/app/ml/object_detector.py` | `FasterRCNN-ResNet50-FPN-v2` runs on CPU (~5–7s/image), making 20+ batch image runs take ~120–160s. | Medium — slow batch UX on CPU-only machines. | Support optional GPU/ONNX acceleration or lightweight detector toggle in future. |
| TD-05 | Vitest Sandbox Warning | `frontend/node_modules/vitest` | In restricted Windows sandboxes, Vitest logs `EPERM` when probing parent `C:\Users\Erica Work\package.json` before running tests. | Low — tests still execute and pass (`1/1`), CI on Linux unaffected. | Documented in `testing_report.md`; no code workaround needed. |
| TD-06 | Missing Labeled Safety Datasets | `backend/app/ml/` | No labeled datasets exist in repo for helmet, seatbelt, debris, or part-level vehicle damage. | Medium — limits vision report granularity. | Kept honestly marked `UNSUPPORTED` / `UNKNOWN` until verified datasets are acquired. |
