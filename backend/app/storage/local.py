"""Local filesystem object storage adapter for development/testing."""

import os
import tempfile
from typing import Optional
from .base import StorageBackend
from ..core.exceptions import NotFoundError


class LocalStorageBackend(StorageBackend):
    def __init__(self, base_dir: str):
        self.base_dir = os.path.abspath(base_dir)
        os.makedirs(self.base_dir, exist_ok=True)

    def _resolve(self, key: str) -> str:
        clean_key = key.lstrip("/\\").replace("..", "")
        full = os.path.abspath(os.path.join(self.base_dir, clean_key))
        if not full.startswith(self.base_dir):
            raise ValueError("Invalid storage key")
        return full

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        path = self._resolve(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return key

    def get_bytes(self, key: str) -> bytes:
        path = self._resolve(key)
        if not os.path.exists(path):
            raise NotFoundError(f"Stored object not found: {key}")
        with open(path, "rb") as f:
            return f.read()

    def exists(self, key: str) -> bool:
        return os.path.exists(self._resolve(key))

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if os.path.exists(path):
            os.remove(path)

    def local_path(self, key: str) -> Optional[str]:
        return self._resolve(key)
