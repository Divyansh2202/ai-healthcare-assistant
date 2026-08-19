"""Provider-agnostic LLM interface.

Everything above this line (agent loop, tools, guardrails) depends only on
these shapes. Swapping Gemini for another provider means writing one new class,
not touching the agent.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from app.config import LLMConfig


@dataclass(slots=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    call_id: str | None = None
    # Gemini 3 attaches an encrypted reasoning signature to function-call parts
    # and rejects the next request (400 INVALID_ARGUMENT) if history replays the
    # call without it. Opaque to us -- captured and echoed back verbatim.
    thought_signature: bytes | None = None


@dataclass(slots=True)
class Usage:
    """Token accounting, captured from the provider's own metadata.

    `thoughts` is separate because reasoning tokens are billed as output but
    are not reliably included in the provider's output-token count -- summing
    naively under-reports cost.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    thoughts_tokens: int = 0
    tool_use_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thoughts_tokens

    @property
    def billable_output_tokens(self) -> int:
        return self.output_tokens + self.thoughts_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            thoughts_tokens=self.thoughts_tokens + other.thoughts_tokens,
            tool_use_tokens=self.tool_use_tokens + other.tool_use_tokens,
        )


@dataclass(slots=True)
class StreamEvent:
    """One chunk off the wire. Exactly one field is populated."""

    text: str | None = None
    tool_call: ToolCall | None = None
    done: bool = False


@dataclass(slots=True)
class TurnResult:
    """What a completed streaming turn produced."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    ttft_ms: float | None = None
    latency_ms: float = 0.0
    model: str = ""
    finish_reason: str | None = None


@dataclass(slots=True)
class StructuredResult:
    """A non-streaming, schema-constrained generation."""

    data: dict[str, Any]
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    model: str = ""


@dataclass(slots=True)
class Message:
    role: str        # "user" | "model" | "tool"
    content: str = ""
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_response: dict[str, Any] | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class LLMProvider(Protocol):
    """The whole surface the agent is allowed to use."""

    def stream_turn(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None,
        config: LLMConfig,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one assistant turn. Tools may be attached; a response schema
        must NOT be -- see generate_structured."""
        ...

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_content: str,
        schema: dict[str, Any],
        config: LLMConfig,
    ) -> StructuredResult:
        """Schema-constrained generation with NO tools attached."""
        ...

    def last_turn(self) -> TurnResult:
        """Metrics for the most recent stream_turn, available once it ends."""
        ...
