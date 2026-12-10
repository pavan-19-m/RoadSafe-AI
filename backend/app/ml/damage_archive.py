"""Validate a labelled image ZIP without extracting user-controlled paths."""

import hashlib
import io
import stat
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from PIL import Image
from sklearn.model_selection import train_test_split

DAMAGE_CLASSES = ["Minor", "Moderate", "Severe"]
MAX_ARCHIVE = 64 * 1024 * 1024
MAX_IMAGE = 8 * 1024 * 1024
SPLITS = {
    "train": "train", "training": "train",
    "validation": "validation", "val": "validation", "valid": "validation",
}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_image(content):
    with Image.open(io.BytesIO(content)) as image:
        if image.format not in IMAGE_FORMATS or image.width * image.height > 16_000_000:
            raise ValueError("Expected a JPEG, PNG or WebP up to 16 megapixels")
        image.verify()
    with Image.open(io.BytesIO(content)) as image:
        return image.convert("RGB")


def archive_path(item):
    name = item.filename.replace(chr(92), "/")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or ":" in name or stat.S_ISLNK(item.external_attr >> 16):
        raise ValueError(f"Unsafe ZIP path: {name}")
    return path


def combine_archives(contents, limit=MAX_ARCHIVE):
    if sum(map(len, contents)) > limit:
        raise ValueError("Combined ZIP uploads exceed the configured limit")
    if len(contents) == 1:
        return contents[0]
    output = io.BytesIO()
    expanded = 0
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as merged:
        for index, content in enumerate(contents):
            with ZipFile(io.BytesIO(content)) as archive:
                for member in archive.infolist():
                    path = archive_path(member)
                    if member.is_dir():
                        continue
                    expanded += member.file_size
                    if expanded > 256 * 1024**2 or member.file_size > MAX_IMAGE:
                        raise ValueError("Image archives exceed the expanded-size limit")
                    merged.writestr(f"source_{index}/{path.as_posix()}", archive.read(member))
    return output.getvalue()


def inspect_archive(content, seed=42, limit=MAX_ARCHIVE):
    if len(content) > limit:
        raise ValueError("ZIP exceeds the configured upload limit")
    labels = {label.lower(): index for index, label in enumerate(DAMAGE_CLASSES)}
    by_split = {"train": [], "validation": [], "unsplit": []}
    seen = set()
    try:
        with ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if len(members) > 5000 or sum(item.file_size for item in members) > 256 * 1024**2:
                raise ValueError("ZIP exceeds the entry or expanded-size limit")
            for item in members:
                name = item.filename
                path = archive_path(item)
                if item.is_dir() or "__MACOSX" in path.parts or path.name.startswith("."):
                    continue
                parts = [part.lower() for part in path.parts[:-1]]
                label_positions = [index for index, part in enumerate(parts) if part in labels]
                if len(label_positions) != 1 or path.suffix.lower() not in {".jpeg", ".jpg", ".png", ".webp"}:
                    raise ValueError(f"Expected an image inside a single severity folder: {name}")
                index = label_positions[0]
                split = SPLITS.get(parts[index - 1], "unsplit") if index else "unsplit"
                if item.file_size > MAX_IMAGE:
                    raise ValueError(f"Image exceeds 8 MiB: {name}")
                try:
                    image = decode_image(archive.read(item))
                except Exception as exc:
                    raise ValueError(f"Unreadable image: {name}") from exc
                digest = hashlib.sha256(image.tobytes()).hexdigest(), image.size
                if digest in seen:
                    raise ValueError(f"Duplicate decoded image: {name}")
                seen.add(digest)
                by_split[split].append((item.filename, labels[parts[index]]))
    except BadZipFile as exc:
        raise ValueError("Invalid ZIP archive") from exc

    train, validation, unsplit = (by_split[key] for key in ("train", "validation", "unsplit"))
    if unsplit:
        if train or validation:
            raise ValueError("Use either class folders or explicit train and validation folders")
        if any(sum(label == index for _, label in unsplit) < 5 for index in range(3)):
            raise ValueError("An automatic split requires at least five unique images per class")
        unsplit.sort()
        train, validation = train_test_split(
            unsplit, test_size=0.2, random_state=seed, stratify=[label for _, label in unsplit],
        )
    if any({label for _, label in subset} != set(range(3)) for subset in (train, validation)):
        raise ValueError("Training and validation must both contain all three severity classes")
    counts = {
        name: {label: sum(y == index for _, y in subset) for index, label in enumerate(DAMAGE_CLASSES)}
        for name, subset in (("train", train), ("validation", validation))
    }
    return train, validation, counts
