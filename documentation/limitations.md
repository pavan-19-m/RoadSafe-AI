# RoadSafe AI -- Known Limitations

1. **Geographic Scope:** The verified tabular dataset (`data/rta_dataset_raw.csv`) originates from Addis Ababa, Ethiopia (2017--2020), not India. Models trained on this dataset do not generalize to Indian traffic conditions without local retraining.
2. **Severe Class Imbalance:** `Fatal` accidents represent only 1.28% (158 of 12,316) of records (23 samples in the held-out test split), limiting per-class Fatal F1 across all models.
3. **Image Dataset Size:** The road hazard CNN dataset contains 112 images (`Plain` vs `Pothole`), yielding 17 test images in the 70/15/15 split; larger multi-region road datasets are needed for production deployment.
4. **No Causal Claims:** SHAP feature attributions and Grad-CAM spatial overlays explain model sensitivity, not causal mechanisms.
5. **Local Runtime Without Docker:** Docker, PostgreSQL, and Redis are not installed on the current Windows host, so local verification ran against SQLite + local object storage + in-process background threads while PostgreSQL, Redis, Celery, MinIO, and Nginx are configured in `docker-compose.yml`.
