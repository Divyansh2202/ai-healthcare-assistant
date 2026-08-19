"""Gemini implementation of LLMProvider.

Two deliberate decisions live here:

1. Tools and a response schema are NEVER attached to the same call. Older
   Gemini models reject the combination outright, and the brief lets the model
   be swapped at runtime -- so the conversational turn carries tools and no
   schema, while summary generation carries a schema and no tools.

2. Automatic function calling is disabled. The SDK can execute tools for us,
   but then the model's proposal reaches a side effect with no application
   code in between. We want that gap: the model proposes, we validate, we
   decide.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from google import genai
from google.genai import types

from app.config import LLMConfig, settings
from app.llm.base import (
    LLMProvider,
    Message,
    StreamEvent,
    StructuredResult,
    ToolCall,
    TurnResult,
    Usage,
)
from app.llm.prefix_cache import PrefixCache
from app.llm.usage import parse_usage

logger = logging.getLogger(__name__)

# How long to skip a model after it sheds load or exhausts quota.
COOLDOWN_SECONDS = 60
MAX_COOLDOWN_SECONDS = 900


async def _prepend(first: Any, rest: Any):
    """Re-attach the chunk consumed to trigger the request, then drain the rest."""
    if first is not None:
        yield first
    if rest is not None:
        async for chunk in rest:
            yield chunk


def _to_contents(
    messages: Sequence[Message], *, include_signatures: bool = True
) -> list[types.Content]:
    """Map our neutral Message list onto Gemini's Content/Part structure.

    `include_signatures` exists because Gemini 3's rules here are asymmetric:
    replaying a function call WITHOUT its thought_signature is rejected, but
    replaying several completed signed calls from earlier turns is also
    rejected (400 INVALID_ARGUMENT) once the history grows. Rather than guess
    the exact rule, the caller tries with signatures and falls back to without.
    """
    contents: list[types.Content] = []
    for message in messages:
        if message.role == "tool":
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=message.tool_name or "unknown",
                            response=message.tool_response or {},
                        )
                    ],
                )
            )
            continue

        parts: list[types.Part] = []
        if message.content:
            parts.append(types.Part.from_text(text=message.content))
        for call in message.tool_calls:
            part = types.Part.from_function_call(name=call.name, args=call.args)
            if call.thought_signature and include_signatures:
                # Required by Gemini 3: replaying a function call without its
                # signature is rejected outright.
                part.thought_signature = call.thought_signature
            parts.append(part)
        if not parts:
            continue
        contents.append(
            types.Content(role="model" if message.role == "model" else "user", parts=parts)
        )
    return contents


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, fallback_models: list[str] | None = None) -> None:
        self._client = genai.Client(api_key=api_key or settings.google_api_key)
        self._last_turn = TurnResult()
        self._fallbacks = fallback_models if fallback_models is not None else settings.fallback_models
        self._prefix_cache = PrefixCache(self._client)
        # Models that reject thinking_config. gemini-3.6-flash returns 400
        # INVALID_ARGUMENT for thinking_budget=0 while 3.5-flash accepts it, so
        # capability is per-model and has to be learned, not assumed.
        self._no_thinking_config: set[str] = set()
        # Models that recently returned 429/503, with the time they may be
        # retried. Without this, a persistently rate-limited primary is probed
        # on every single call and each turn pays the full failure latency
        # before falling back -- measured at ~48s per turn once a free-tier
        # daily quota was exhausted.
        self._cooldown_until: dict[str, float] = {}

    def _model_chain(self, primary: str) -> list[str]:
        """Primary first, then configured fallbacks, without duplicates.

        Models in cooldown are moved to the back rather than dropped: if every
        model is cooling down we still try, because a stale cooldown must never
        turn into a hard outage.
        """
        chain = [primary]
        for model in self._fallbacks:
            if model not in chain:
                chain.append(model)

        now = time.time()
        ready = [m for m in chain if self._cooldown_until.get(m, 0.0) <= now]
        cooling = [m for m in chain if self._cooldown_until.get(m, 0.0) > now]
        return ready + cooling

    def _mark_cooldown(self, model: str, exc: Exception) -> None:
        """Respect the provider's own retryDelay when it gives one."""
        seconds = COOLDOWN_SECONDS
        match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", str(exc))
        if match:
            seconds = max(seconds, min(int(match.group(1)), MAX_COOLDOWN_SECONDS))
        self._cooldown_until[model] = time.time() + seconds
        logger.warning("model %s in cooldown for %ss", model, seconds)

    @staticmethod
    def _is_capability_error(exc: Exception) -> bool:
        """A 400 means we sent something this model does not accept. Retrying
        the same request is pointless; retrying a reduced one is not."""
        text = str(exc)
        return "400" in text or "INVALID_ARGUMENT" in text

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """503/UNAVAILABLE and 429 are capacity problems -- another model may
        serve them. A 4xx is our bug and must surface immediately."""
        text = str(exc)
        return "503" in text or "UNAVAILABLE" in text or "429" in text or "RESOURCE_EXHAUSTED" in text

    # ------------------------------ streaming ------------------------------

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        config: LLMConfig,
    ) -> AsyncIterator[StreamEvent]:
        gen_config = types.GenerateContentConfig(
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            frequency_penalty=config.frequency_penalty,
            # We drive the tool loop ourselves; see module docstring.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if config.thinking_budget is not None:
            gen_config.thinking_config = types.ThinkingConfig(
                thinking_budget=config.thinking_budget
            )

        tool_objects: list[types.Tool] | None = (
            [types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in tools])]
            if tools
            else None
        )

        # The system prompt and tool declarations are identical on every request,
        # so serve them from a provider-side cache when the key allows it. When
        # a cache is in use they must NOT also be sent inline -- the API rejects
        # the combination.
        cached_name = None
        if settings.prefix_cache_enabled:
            cached_name = await self._prefix_cache.get_or_create(
                model=config.model, system_prompt=system_prompt, tools=tool_objects
            )

        if cached_name:
            gen_config.cached_content = cached_name
        else:
            gen_config.system_instruction = system_prompt
            if tool_objects:
                gen_config.tools = list(tool_objects)

        started = time.perf_counter()
        ttft_ms: float | None = None
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = Usage()
        finish_reason: str | None = None
        contents = _to_contents(messages)
        contents_without_signatures = _to_contents(messages, include_signatures=False)
        signatures_present = any(
            part.thought_signature for content in contents for part in (content.parts or [])
        )

        # Open the stream, falling back on capacity errors. Once the first
        # chunk has been yielded we are committed -- switching models
        # mid-response would splice two different answers together.
        stream = None
        first_chunk = None
        used_model = config.model
        last_error: Exception | None = None
        for model_name in self._model_chain(config.model):
            try:
                if model_name != config.model and gen_config.cached_content:
                    # The cache is bound to the primary model. Fall back inline.
                    gen_config.cached_content = None
                    gen_config.system_instruction = system_prompt
                    if tool_objects:
                        gen_config.tools = list(tool_objects)

                if model_name in self._no_thinking_config:
                    gen_config.thinking_config = None

                try:
                    candidate_stream = await self._client.aio.models.generate_content_stream(
                        model=model_name, contents=contents, config=gen_config
                    )
                    # Awaiting the call above does NOT issue the request -- the
                    # SDK defers it to the first iteration. Pulling one chunk
                    # here is what actually surfaces a 429/503/400 inside this
                    # try block; without it the error escaped the loop and no
                    # fallback ever ran.
                    #
                    # aiter() first, not anext() directly: when the OpenInference
                    # instrumentor is active it substitutes a wrapper object that
                    # implements __aiter__ but not __anext__, and calling anext()
                    # on it raises TypeError. Enabling tracing broke every chat
                    # turn until this was found.
                    candidate_stream = aiter(candidate_stream)
                    first_chunk = await anext(candidate_stream)
                except Exception as exc:
                    # A 400 means we sent something this model will not accept.
                    # Two known causes, each with a cheaper fix than giving up.
                    if not self._is_capability_error(exc):
                        raise

                    # (a) the model rejects thinking_config entirely
                    if (
                        gen_config.thinking_config is not None
                        and model_name not in self._no_thinking_config
                    ):
                        self._no_thinking_config.add(model_name)
                        logger.warning(
                            "%s rejected thinking_config; retrying without it", model_name
                        )
                        gen_config.thinking_config = None
                        candidate_stream = await self._client.aio.models.generate_content_stream(
                            model=model_name, contents=contents, config=gen_config
                        )
                        first_chunk = await anext(aiter(candidate_stream))

                    # (b) replayed thought signatures from earlier turns are
                    #     rejected once the history contains several of them
                    elif signatures_present:
                        logger.warning(
                            "%s rejected the request with replayed thought signatures; "
                            "retrying without them", model_name
                        )
                        candidate_stream = await self._client.aio.models.generate_content_stream(
                            model=model_name,
                            contents=contents_without_signatures,
                            config=gen_config,
                        )
                        first_chunk = await anext(aiter(candidate_stream))
                    else:
                        raise

                stream = candidate_stream
                used_model = model_name
                if model_name != config.model:
                    logger.warning("model %s unavailable; served by %s", config.model, model_name)
                break
            except StopAsyncIteration:
                # Model returned an empty stream: treat as served, nothing to emit.
                stream, first_chunk, used_model = None, None, model_name
                break
            except Exception as exc:
                last_error = exc
                if not self._is_retryable(exc):
                    raise
                self._mark_cooldown(model_name, exc)
                logger.warning(
                    "model %s unavailable (%s); trying next", model_name, exc.__class__.__name__
                )
        else:
            raise last_error if last_error else RuntimeError("no model available")

        async for chunk in _prepend(first_chunk, stream):
            # First chunk carrying anything the user could see stops the clock.
            if chunk.usage_metadata is not None:
                usage = parse_usage(chunk.usage_metadata)

            for candidate in chunk.candidates or []:
                if candidate.finish_reason is not None:
                    finish_reason = str(candidate.finish_reason)
                for part in (candidate.content.parts if candidate.content else None) or []:
                    # Bind before testing so the None-narrowing is real rather
                    # than implied by a getattr() the type checker cannot follow.
                    function_call = part.function_call
                    text = part.text

                    if function_call is not None:
                        call = ToolCall(
                            name=function_call.name or "",
                            args=dict(function_call.args or {}),
                            call_id=function_call.id,
                            thought_signature=part.thought_signature,
                        )
                        tool_calls.append(call)
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000
                        yield StreamEvent(tool_call=call)
                    elif text:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000
                        text_parts.append(text)
                        yield StreamEvent(text=text)

        latency_ms = (time.perf_counter() - started) * 1000
        self._last_turn = TurnResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
            model=used_model,
            finish_reason=finish_reason,
        )
        yield StreamEvent(done=True)

    def last_turn(self) -> TurnResult:
        return self._last_turn

    # ----------------------------- structured ------------------------------

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: dict[str, Any],
        config: LLMConfig,
    ) -> StructuredResult:
        gen_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
            # NOTE: no tools here, on purpose.
        )
        if config.thinking_budget is not None:
            gen_config.thinking_config = types.ThinkingConfig(thinking_budget=config.thinking_budget)

        contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_content)])]
        started = time.perf_counter()

        response = None
        used_model = config.model
        last_error: Exception | None = None
        for model_name in self._model_chain(config.model):
            try:
                response = await self._client.aio.models.generate_content(
                    model=model_name, contents=contents, config=gen_config
                )
                used_model = model_name
                break
            except Exception as exc:
                last_error = exc
                if not self._is_retryable(exc):
                    raise
                self._mark_cooldown(model_name, exc)
                logger.warning("summary model %s unavailable; trying next", model_name)
        if response is None:
            raise last_error if last_error else RuntimeError("no model available")

        latency_ms = (time.perf_counter() - started) * 1000

        raw = (response.text or "").strip()
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            logger.warning("structured output was not valid JSON; returning empty")
            data = {}

        return StructuredResult(
            data=data,
            usage=parse_usage(response.usage_metadata),
            latency_ms=latency_ms,
            model=used_model,
        )
