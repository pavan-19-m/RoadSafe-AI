"""Storage factory returning configured object storage backend."""

from functools import lru_cache
from ..core.config import get_settings
from .base import StorageBackend
from .local import LocalStorageBackend
from .s3 import S3StorageBackend


@lru_cache
def get_storage() -> StorageBackend:
    settings = get_settings()
    if settings.STORAGE_BACKEND.lower() in ("s3", "minio"):
        return S3StorageBackend(
            endpoint_url=settings.S3_ENDPOINT_URL,
            access_key=settings.S3_ACCESS_KEY,
            secret_key=settings.S3_SECRET_KEY,
            bucket_name=settings.S3_BUCKET_NAME,
            region=settings.S3_REGION,
        )
    return LocalStorageBackend(base_dir=settings.LOCAL_STORAGE_DIR)
