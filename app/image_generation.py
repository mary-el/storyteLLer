"""Generate image attachments with the OpenAI Images API."""

from __future__ import annotations

import asyncio
import base64
from json import JSONDecodeError
from pathlib import Path

import openai
from openai import AsyncOpenAI

from app import images
from app.config.schema import ImageGenerationConfig
from app.state.schemas import Character, World

REQUEST_TIMEOUT_SECONDS = 180.0


class ImageGenerationError(Exception):
    """Base class for image generation failures."""


class ImageGenerationUnavailable(ImageGenerationError):
    """Generation is not configured, or there is nowhere to store the result."""


class MissingImageDescription(ImageGenerationError):
    """The target has no visual description to generate from."""


class ImageProviderError(ImageGenerationError):
    """The provider rejected or failed the request."""


class ImageTimeoutError(ImageGenerationError):
    """The provider did not respond before the deadline."""


class InvalidImageResult(ImageGenerationError):
    """The provider returned a missing, malformed, or oversized image."""


def require_settings(
    settings: ImageGenerationConfig | None, saves_dir: Path | None
) -> ImageGenerationConfig:
    """Return the generation settings, or raise when generation is unavailable."""
    if settings is None:
        raise ImageGenerationUnavailable("Image generation is not enabled.")
    if saves_dir is None:
        raise ImageGenerationUnavailable("Image generation requires a save directory.")
    return settings


def compose_prompt(settings: ImageGenerationConfig, subject: World | Character) -> str:
    """Return the default prompt for an image of `subject`."""
    description = subject.image_description()
    if description is None:
        raise MissingImageDescription("Add a description before generating an image.")
    if isinstance(subject, World):
        return settings.world_prompt.format(world=description)
    return settings.character_prompt.format(character=description)


async def generate_attachment(
    settings: ImageGenerationConfig | None,
    saves_dir: Path | None,
    story_id: str,
    subject: World | Character,
    *,
    prompt: str | None = None,
) -> str:
    """Generate one image of `subject` and store it, returning the attachment filename.

    `prompt` replaces the composed prompt for this generation only and is used as
    given. Checks prerequisites before any provider call. Raises ImageGenerationError
    subclasses for unavailable configuration, a missing description or prompt, or
    provider and output failures. OSError propagates when the file cannot be written.
    """
    settings = require_settings(settings, saves_dir)
    if prompt is None:
        prompt = compose_prompt(settings, subject)
    elif not prompt.strip():
        raise MissingImageDescription("Enter a prompt before generating.")
    data = await generate_image(model=settings.model, prompt=prompt)
    try:
        return await asyncio.to_thread(images.save_image, saves_dir, story_id, data)
    except images.InvalidImage as exc:
        raise InvalidImageResult(str(exc)) from exc


def _decode(response: object) -> bytes:
    data = getattr(response, "data", None)
    if not isinstance(data, list) or not data:
        raise InvalidImageResult("Image provider returned no image data.")
    payload = getattr(data[0], "b64_json", None)
    if not isinstance(payload, str) or not payload:
        raise InvalidImageResult("Image provider returned no usable Base64 image data.")
    # Reject oversized payloads before decoding (Base64 inflates by 4/3).
    if len(payload) > (images.MAX_IMAGE_BYTES + 2) // 3 * 4:
        raise InvalidImageResult("Generated image exceeds the size limit.")
    try:
        decoded = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise InvalidImageResult("Image provider returned malformed Base64.") from exc
    if not decoded:
        raise InvalidImageResult("Image provider returned an empty image.")
    if len(decoded) > images.MAX_IMAGE_BYTES:
        raise InvalidImageResult("Generated image exceeds the size limit.")
    return decoded


async def generate_image(
    *,
    model: str,
    prompt: str,
    client: AsyncOpenAI | None = None,
) -> bytes:
    """Generate one image and return its decoded bytes.

    ``client`` may be supplied for testing; otherwise one is created from
    environment credentials.
    """
    owns_client = client is None
    try:
        if client is None:
            client = AsyncOpenAI(max_retries=0)
        # The SDK timeout applies per network operation; bound the whole request too.
        async with asyncio.timeout(REQUEST_TIMEOUT_SECONDS):
            response = await client.images.generate(
                model=model,
                prompt=prompt,
                n=1,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
    except (openai.APITimeoutError, TimeoutError) as exc:
        raise ImageTimeoutError("Image generation timed out.") from exc
    except (JSONDecodeError, UnicodeDecodeError, openai.APIResponseValidationError) as exc:
        raise InvalidImageResult("Image provider returned an invalid response.") from exc
    except openai.OpenAIError as exc:
        raise ImageProviderError(f"Image provider error: {exc}") from exc
    finally:
        if owns_client and client is not None:
            await client.close()
    return _decode(response)
