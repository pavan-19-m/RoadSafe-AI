"""Upload validation for CSV datasets and road hazard images."""

import io
import os
import re
import uuid
from PIL import Image, ImageOps
from ..core.config import get_settings
from ..core.exceptions import AppError

ALLOWED_CSV_EXTENSIONS = {".csv", ".txt"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]")


def sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename or "upload")
    cleaned = SAFE_FILENAME_RE.sub("_", base)
    return f"{uuid.uuid4().hex[:12]}_{cleaned[:100]}"


def validate_csv_upload(filename: str, content: bytes) -> None:
    settings = get_settings()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if not content:
        raise AppError("Uploaded CSV file is empty", status_code=400)
    if len(content) > max_bytes:
        raise AppError(
            f"CSV file exceeds {settings.MAX_UPLOAD_SIZE_MB} MB limit",
            status_code=413,
        )
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_CSV_EXTENSIONS:
        raise AppError("Use .csv or delimited .txt files", status_code=415)
    # Reject binary/executable signatures (MZ, ELF, ZIP, PDF, HTML scripts)
    head = content[:64].lstrip()
    if head.startswith((b"MZ", b"\x7fELF", b"PK\x03\x04", b"%PDF", b"<html", b"<!DOCTYPE", b"<script")):
        raise AppError("File content rejected: invalid or unsafe CSV payload", status_code=400)
    if b"\x00" in content[:65536]:
        raise AppError("File content rejected: binary or null bytes detected in CSV payload", status_code=400)


def validate_image_upload(filename: str, content: bytes) -> Image.Image:
    settings = get_settings()
    max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if not content:
        raise AppError("Uploaded image is empty", status_code=400)
    if len(content) > max_bytes:
        raise AppError(
            f"Image exceeds {settings.MAX_IMAGE_SIZE_MB} MB limit",
            status_code=413,
        )
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise AppError("Unsupported image format. Use JPG, PNG, or WEBP.", status_code=415)

    Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
        with Image.open(io.BytesIO(content)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            w, h = rgb.size
            if w < 16 or h < 16 or w * h > settings.MAX_IMAGE_PIXELS:
                raise AppError("Image dimensions out of permitted bounds", status_code=400)
            return rgb
    except AppError:
        raise
    except Exception:
        raise AppError("Corrupted or invalid image file", status_code=400)
