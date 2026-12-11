"""API v1 router aggregator."""

from fastapi import APIRouter
from . import damage, settings
from . import admin, auth, datasets, explanations, images, models, predictions, reports, system, training, users

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(datasets.router)
api_router.include_router(training.router)
api_router.include_router(models.router)
api_router.include_router(predictions.router)
api_router.include_router(explanations.router)
api_router.include_router(images.router)
api_router.include_router(damage.router)
api_router.include_router(reports.router)
api_router.include_router(admin.router)
api_router.include_router(settings.router)
