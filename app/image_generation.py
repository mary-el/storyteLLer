"""Async client for the OpenAI Images API."""

from __future__ import annotations

import base64
from typing import Any

import openai
from openai import AsyncOpenAI

from app import images

REQUEST_TIMEOUT_SECONDS = 180.0


class ImageGenerationError(Exception):
    """Base class for image generation failures."""


class ImageProviderError(ImageGenerationError):
    """The provider rejected or failed the request."""


class ImageTimeoutError(ImageGenerationError):
    """The provider did not respond before the deadline."""


class InvalidImageResult(ImageGenerationError):
    """The provider returned a missing, malformed, or oversized image."""


def compose_prompt(template: str, **values: str) -> str:
    """Format a configured prompt, e.g. ``compose_prompt(prompt, world=text)``."""
    return template.format(**values)


def _decode(response: Any) -> bytes:
    data = getattr(response, "data", None)
    payload = getattr(data[0], "b64_json", None) if data else None
    if not payload:
        raise InvalidImageResult("Image provider returned no image data.")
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
    if client is None:
        client = AsyncOpenAI(timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    try:
        response = await client.images.generate(
            model=model,
            prompt=prompt,
            n=1,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except openai.APITimeoutError as exc:
        raise ImageTimeoutError("Image generation timed out.") from exc
    except openai.OpenAIError as exc:
        raise ImageProviderError(f"Image provider error: {exc}") from exc
    finally:
        if owns_client:
            await client.close()
    return _decode(response)
