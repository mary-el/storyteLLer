"""Manage image attachments beside story saves."""

from __future__ import annotations

import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import error as StructError
from tempfile import NamedTemporaryFile

from PIL import Image

MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_PIXELS = 20_000_000
_IMAGE_EXTENSIONS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
_IMAGE_MEDIA_TYPES = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}


class InvalidImage(ValueError):
    """The supplied file could not be accepted as an image attachment."""


class ImageTooLarge(InvalidImage):
    """The supplied file exceeds MAX_IMAGE_BYTES."""


class ImageStorageUnavailable(RuntimeError):
    """There is no save directory to keep attachments in."""


def check_size(data: bytes) -> None:
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageTooLarge("Image exceeds 10 MiB.")


def _image_extension(data: bytes) -> str:
    try:
        with Image.open(BytesIO(data), formats=tuple(_IMAGE_EXTENSIONS)) as image:
            extension = _IMAGE_EXTENSIONS[image.format]
            if image.width * image.height > _MAX_PIXELS or getattr(image, "is_animated", False):
                raise ValueError("Unsupported image dimensions or animation")
            image.verify()
        # verify() checks the file structure. Reopen the source to check pixel decoding.
        with Image.open(BytesIO(data), formats=tuple(_IMAGE_EXTENSIONS)) as image:
            image.load()
    except (
        OSError,
        ValueError,
        SyntaxError,
        EOFError,
        StructError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImage(
            "Expected a still PNG, JPEG, or WebP image up to 20 megapixels."
        ) from exc
    return extension


def _image_folder(saves_dir: Path, story_id: str) -> Path:
    if not story_id or any(separator in story_id for separator in ("/", "\\", ":", "\0")):
        raise OSError("Invalid story ID for image storage")
    try:
        folder = saves_dir.resolve() / f"{story_id}.images"
        if folder.resolve() != folder:
            raise OSError("Image directory resolves outside its expected location")
    except RuntimeError as exc:
        raise OSError("Could not resolve image directory") from exc
    return folder


def save_image(saves_dir: Path, story_id: str, data: bytes) -> str:
    """Validate and store an image, returning its generated filename."""
    check_size(data)
    extension = _image_extension(data)
    filename = f"{sha256(data).hexdigest()}.{extension}"
    folder = _image_folder(saves_dir, story_id)
    folder.mkdir(parents=True, exist_ok=True)

    temporary_path = None
    try:
        with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(data)
        temporary_path.replace(folder / filename)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return filename


def read_image(saves_dir: Path, story_id: str, filename: str) -> tuple[bytes, str] | None:
    """Return an attachment's bytes and media type, or None if unavailable."""
    asset = find_image(saves_dir, story_id, filename)
    if asset is None:
        return None
    try:
        return asset[0].read_bytes(), asset[1]
    except OSError:
        return None


def find_image(saves_dir: Path, story_id: str, filename: str) -> tuple[Path, str] | None:
    """Resolve an attachment stored under its generated filename."""
    digest, _, extension = filename.rpartition(".")
    media_type = _IMAGE_MEDIA_TYPES.get(extension)
    if media_type is None or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None

    try:
        path = _image_folder(saves_dir, story_id) / filename
        if path.resolve() == path and path.is_file():
            return path, media_type
    except (OSError, RuntimeError):
        return None
    return None
