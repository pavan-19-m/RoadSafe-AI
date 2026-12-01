"""Abstract object storage interface."""

from abc import ABC, abstractmethod
from typing import Optional


class StorageBackend(ABC):
    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Store bytes at object key and return canonical URI/key."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Retrieve raw bytes for object key."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if object key exists."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete object key if present."""

    @abstractmethod
    def local_path(self, key: str) -> Optional[str]:
        """Return local filesystem path if backed by local disk, else None."""
