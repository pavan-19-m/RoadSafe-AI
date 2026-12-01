"""S3/MinIO-compatible object storage adapter."""

from typing import Optional
import boto3
from botocore.exceptions import ClientError
from .base import StorageBackend
from ..core.exceptions import NotFoundError


class S3StorageBackend(StorageBackend):
    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket_name: str,
        region: str = "us-east-1",
    ):
        self.bucket = bucket_name
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        clean_key = key.lstrip("/")
        self.client.put_object(
            Bucket=self.bucket,
            Key=clean_key,
            Body=data,
            ContentType=content_type,
        )
        return clean_key

    def get_bytes(self, key: str) -> bytes:
        clean_key = key.lstrip("/")
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=clean_key)
            return resp["Body"].read()
        except ClientError:
            raise NotFoundError(f"Stored object not found: {key}")

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key.lstrip("/"))
            return True
        except ClientError:
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key.lstrip("/"))

    def local_path(self, key: str) -> Optional[str]:
        return None
