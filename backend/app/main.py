"""FastAPI application entrypoint for RoadSafe AI."""

import os
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.v1.router import api_router
from .core.config import get_settings
from .core.exceptions import register_exception_handlers
from .core.logging import configure_logging, request_id_ctx
from .core.metrics import HTTP_REQUEST_DURATION, HTTP_REQUESTS_TOTAL
from .db.base import Base
from .db.models import TrainingJob, User
from .db.session import SessionLocal, engine
from .security.auth import hash_password


def bootstrap_default_users() -> None:
    """Seeds default research accounts if database has zero users."""
    db = SessionLocal()
    try:
        if db.query(User).count() == 0:
            defaults = [
                ("admin@roadsafe.ai", "System Administrator", "Admin@12345", "ADMIN"),
                ("analyst@roadsafe.ai", "ML Research Analyst", "Analyst@12345", "ANALYST"),
                ("viewer@roadsafe.ai", "Academic Reviewer", "Viewer@12345", "VIEWER"),
            ]
            for email, name, pwd, role in defaults:
                db.add(User(
                    email=email,
                    full_name=name,
                    password_hash=hash_password(pwd),
                    role=role,
                    is_active=True,
                ))
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.LOG_LEVEL, json_logs=(settings.APP_ENV == "production"))
    if settings.SENTRY_DSN:
        import sentry_sdk
        sentry_sdk.init(dsn=settings.SENTRY_DSN, traces_sample_rate=0.1)
    Base.metadata.create_all(bind=engine)
    bootstrap_default_users()
    from .services.image_service import register_bundled_road_model
    from .services.bundled_runtime_service import restore_bundled_runtime
    with SessionLocal() as db:
        restore_bundled_runtime(db)
        register_bundled_road_model(db)
        # The desktop launcher runs one API process. Local threads do not survive restarts.
        for job in db.query(TrainingJob).filter(TrainingJob.status.in_(["RUNNING", "QUEUED"]),
                                                TrainingJob.celery_task_id.is_(None)).all():
            job.status = "INTERRUPTED" if job.model_type == "batch_shap" else "FAILED"
            job.error_message = "Interrupted by an application restart. Resume the batch or retry training."
        db.commit()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="RoadSafe AI",
        description="Intelligent Road Accident Severity Prediction and Visual Analysis System",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
    )

    @app.middleware("http")
    async def observability_and_security_headers(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request_id_ctx.set(req_id)
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0

        path = request.url.path
        HTTP_REQUESTS_TOTAL.labels(request.method, path, str(response.status_code)).inc()
        HTTP_REQUEST_DURATION.labels(request.method, path).observe(elapsed)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.API_V1_PREFIX)

    # Serve compiled Vite React frontend if present
    frontend_dist = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist")
    )
    assets_dir = os.path.join(frontend_dist, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    samples_dir = os.path.join(frontend_dist, "samples")
    if os.path.isdir(samples_dir):
        app.mount("/samples", StaticFiles(directory=samples_dir), name="samples")

    index_html = os.path.join(frontend_dist, "index.html")
    if os.path.isfile(index_html):
        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                return {"detail": "Not found"}
            return FileResponse(index_html)

    return app


app = create_app()
