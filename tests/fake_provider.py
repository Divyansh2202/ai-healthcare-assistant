"""A scripted LLMProvider.

Lets us assert the agent's control flow -- which tools it called, in what
order, what it did with the results -- with no network call, no API key and no
rate limit. Everything in test_agent_loop.py runs offline and deterministically.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.config import LLMConfig
from app.llm.base import (
    Message,
    StreamEvent,
    StructuredResult,
    ToolCall,
    TurnResult,
    Usage,
)


class FakeProvider:
    """Replays a script of turns. Each entry is (text, [tool_calls])."""

    def __init__(
        self,
        script: list[tuple[str, list[ToolCall]]],
        *,
        structured_response: dict[str, Any] | None = None,
    ) -> None:
        self.script = list(script)
        self.calls_seen: list[str] = []
        self.system_prompts_seen: list[str] = []
        self.messages_seen: list[list[Message]] = []
        self.structured_calls: list[str] = []
        self._structured_response = structured_response
        self._last = TurnResult()

    async def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None,
        config: LLMConfig,
    ) -> AsyncIterator[StreamEvent]:
        self.system_prompts_seen.append(system_prompt)
        self.messages_seen.append(list(messages))

        text, tool_calls = self.script.pop(0) if self.script else ("", [])

        if text:
            # Emit word-by-word so tests exercise the incremental path rather
            # than a single lump the sentence buffer never has to split.
            for i, word in enumerate(text.split(" ")):
                yield StreamEvent(text=(word if i == 0 else " " + word))
        for call in tool_calls:
            self.calls_seen.append(call.name)
            yield StreamEvent(tool_call=call)

        self._last = TurnResult(
            text=text,
            tool_calls=list(tool_calls),
            usage=Usage(input_tokens=100, output_tokens=20, cached_tokens=60, thoughts_tokens=5),
            ttft_ms=12.0,
            latency_ms=40.0,
            model=config.model,
        )
        yield StreamEvent(done=True)

    def last_turn(self) -> TurnResult:
        return self._last

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: dict[str, Any],
        config: LLMConfig,
    ) -> StructuredResult:
        self.structured_calls.append(user_content)
        data = self._structured_response or {
            "chief_complaint": "reported symptoms",
            # Echo the ledger slice back, so a test can prove the summariser
            # was handed only one department's symptoms.
            "history": user_content,
            "reported_duration": "not reported",
            "reported_severity": "unknown",
            "relevant_negatives": [],
            "suggested_questions": [],
        }
        return StructuredResult(
            data=data, usage=Usage(input_tokens=50, output_tokens=30), model=config.model
        )


def call(name: str, **args) -> ToolCall:
    return ToolCall(name=name, args=args)
