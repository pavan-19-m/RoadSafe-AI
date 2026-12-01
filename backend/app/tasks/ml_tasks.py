"""Celery background tasks for ML training and heavy workloads."""

from .celery_app import celery_app
from ..services.training_service import execute_training_job


@celery_app.task(name="roadsafe.train_tabular_job", bind=True)
def run_tabular_training_task(self, job_id: str) -> dict:
    execute_training_job(job_id)
    return {"job_id": job_id, "status": "finished"}
