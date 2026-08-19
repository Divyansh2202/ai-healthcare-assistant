"""Provider-level regressions found against the live API.

Each of these cost real debugging time and would silently return without a test.
No network: the client is stubbed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import settings
from app.llm.base import Message
from app.llm.gemini import GeminiProvider


class _AiterOnlyStream:
    """Mimics the object the OpenInference instrumentor substitutes.

    It implements __aiter__ but NOT __anext__. Calling anext() on it raises
    TypeError, which broke every chat turn the moment Langfuse tracing was
    enabled -- the provider must go through aiter() first.
    """

    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __aiter__(self):
        async def gen():
            for chunk in self._chunks:
                yield chunk
        return gen()


def _chunk(text: str):
    part = SimpleNamespace(function_call=None, text=text, thought_signature=None)
    content = SimpleNamespace(parts=[part])
    candidate = SimpleNamespace(content=content, finish_reason=None)
    return SimpleNamespace(candidates=[candidate], usage_metadata=None)


def _provider_with(stream_obj) -> GeminiProvider:
    provider = GeminiProvider(api_key="unused", fallback_models=[])

    async def fake_stream(**_kwargs):
        return stream_obj

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=fake_stream))
    )
    # Prefix caching would try a real API call.
    settings.prefix_cache_enabled = False
    return provider


async def test_stream_survives_an_aiter_only_wrapper():
    """The instrumentor's wrapper is not an async iterator; anext() on it is a
    TypeError. This is the exact failure enabling tracing caused."""
    provider = _provider_with(_AiterOnlyStream([_chunk("Hello "), _chunk("there.")]))

    texts = []
    async for event in provider.stream_turn(
        system_prompt="sys",
        messages=[Message(role="user", content="hi")],
        tools=None,
        config=settings.default_llm_config(),
    ):
        if event.text:
            texts.append(event.text)

    assert "".join(texts) == "Hello there."


async def test_the_chunk_consumed_to_trigger_the_request_is_not_lost():
    """The first chunk is pulled inside the try block to surface 429/503 in
    time to fall back. It must still reach the caller."""
    provider = _provider_with(_AiterOnlyStream([_chunk("first"), _chunk("-second")]))

    texts = [
        event.text
        async for event in provider.stream_turn(
            system_prompt="sys",
            messages=[Message(role="user", content="hi")],
            tools=None,
            config=settings.default_llm_config(),
        )
        if event.text
    ]
    assert texts[0] == "first"
    assert "".join(texts) == "first-second"


async def test_an_empty_stream_does_not_raise():
    provider = _provider_with(_AiterOnlyStream([]))
    events = [
        e
        async for e in provider.stream_turn(
            system_prompt="sys",
            messages=[Message(role="user", content="hi")],
            tools=None,
            config=settings.default_llm_config(),
        )
    ]
    assert events and events[-1].done


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        ("503 UNAVAILABLE", True),
        ("429 RESOURCE_EXHAUSTED", True),
        ("401 UNAUTHENTICATED", False),
        ("404 NOT_FOUND", False),
    ],
)
def test_only_capacity_errors_trigger_fallback(error, retryable):
    provider = GeminiProvider(api_key="unused")
    assert provider._is_retryable(Exception(error)) is retryable
