import asyncio
import base64
from types import SimpleNamespace

import httpx
import openai
import pytest

from app import image_generation as ig
from app import images


class FakeImages:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, **kwargs):
        self.images = FakeImages(**kwargs)


def gen(**kw):
    return asyncio.run(ig.generate_image(model="m", prompt="p", **kw))


def _response(payload):
    return SimpleNamespace(data=[SimpleNamespace(b64_json=payload)])


def test_returns_decoded_bytes_and_sends_arguments():
    client = FakeClient(response=_response(base64.b64encode(b"png-bytes").decode()))
    result = gen(client=client)
    assert result == b"png-bytes"
    call = client.images.calls[0]
    assert call["model"] == "m"
    assert call["prompt"] == "p"
    assert call["n"] == 1
    assert call["timeout"] == 180


@pytest.mark.parametrize(
    "response",
    [
        None,
        SimpleNamespace(data=[]),
        SimpleNamespace(data=None),
        SimpleNamespace(data={"b64_json": "cG5n"}),
        SimpleNamespace(data=123),
        SimpleNamespace(data=[SimpleNamespace()]),
        _response(None),
        _response(""),
        _response(123),
        _response(b"cG5n"),
        _response("not base64!!"),
        _response(base64.b64encode(b"x" * (images.MAX_IMAGE_BYTES + 1)).decode()),
    ],
)
def test_invalid_results(response):
    with pytest.raises(ig.InvalidImageResult):
        gen(client=FakeClient(response=response))


def test_provider_and_timeout_errors_are_distinct():
    request = httpx.Request("POST", "https://example.test")
    with pytest.raises(ig.ImageTimeoutError):
        gen(client=FakeClient(error=openai.APITimeoutError(request)))
    with pytest.raises(ig.ImageProviderError):
        gen(client=FakeClient(error=openai.APIConnectionError(request=request)))


def test_overall_deadline_maps_to_timeout(monkeypatch):
    class SlowImages:
        async def generate(self, **kwargs):
            await asyncio.sleep(5)

    monkeypatch.setattr(ig, "REQUEST_TIMEOUT_SECONDS", 0.01)
    client = SimpleNamespace(images=SlowImages())
    with pytest.raises(ig.ImageTimeoutError):
        gen(client=client)
