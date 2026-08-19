"""Token accounting and cost.

The provider's own usageMetadata is the source of truth. We parse it by hand
rather than trusting a tracer's arithmetic, because:
  - reasoning ("thoughts") tokens are billed as output but are not reliably
    inside the reported output-token count;
  - tracing backends may already net cached tokens out of the input count, so
    subtracting them again double-counts.
"""

from __future__ import annotations

from typing import Any

from app.llm.base import Usage

# USD per 1M tokens, as (uncached input, output, cached input).
#
# Cached input is billed at roughly a 90% discount, which is why cached_tokens
# is tracked separately rather than folded into the input count -- charging
# cache hits at full rate would materially overstate spend on a system like
# this one, where a large stable prompt prefix is re-sent on every turn.
#
# Verified 2026-08-18 against published pricing. Public sources disagreed on
# gemini-3.5-flash (launch $1.50/$9.00 vs a later reported cut to $0.75), so
# the higher figure is used: over-reporting cost is the safer error. Re-check
# before quoting these numbers anywhere that matters.
PRICING: dict[str, tuple[float, float, float]] = {
    "gemini-3.5-flash": (1.50, 9.00, 0.15),
    "gemini-3.5-flash-lite": (0.50, 3.00, 0.05),
    "gemini-3.7-flash": (0.75, 3.75, 0.075),
    "gemini-3.6-flash": (0.75, 3.75, 0.075),
    "gemini-3-flash-preview": (0.25, 1.50, 0.025),
    "gemini-flash-latest": (0.75, 3.75, 0.075),
}
_FALLBACK_PRICE = (1.50, 9.00, 0.15)


def _as_int(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def parse_usage(usage_metadata: Any) -> Usage:
    """Read google.genai usage metadata defensively.

    Field availability varies by model and API version, so every field is
    optional and missing ones are zero rather than an exception.
    """
    if usage_metadata is None:
        return Usage()

    get = (
        usage_metadata.get
        if isinstance(usage_metadata, dict)
        else lambda k, d=None: getattr(usage_metadata, k, d)
    )

    prompt = _as_int(get("prompt_token_count"))
    cached = _as_int(get("cached_content_token_count"))
    output = _as_int(get("candidates_token_count"))
    thoughts = _as_int(get("thoughts_token_count"))
    tool_use = _as_int(get("tool_use_prompt_token_count"))

    return Usage(
        input_tokens=prompt,
        output_tokens=output,
        cached_tokens=cached,
        thoughts_tokens=thoughts,
        tool_use_tokens=tool_use,
    )


def estimate_cost_usd(usage: Usage, model: str) -> float:
    """Cost for one call.

    prompt_token_count already INCLUDES cached tokens, so the uncached portion
    is the difference. Billing the whole prompt at the full rate would ignore
    the cache discount entirely and overstate spend.

    Reasoning tokens are billed as output and are not inside the reported
    output count, hence billable_output_tokens rather than output_tokens.
    """
    input_price, output_price, cached_price = PRICING.get(model, _FALLBACK_PRICE)
    cached = min(usage.cached_tokens, usage.input_tokens)
    uncached = max(usage.input_tokens - cached, 0)
    return round(
        (uncached / 1_000_000) * input_price
        + (cached / 1_000_000) * cached_price
        + (usage.billable_output_tokens / 1_000_000) * output_price,
        6,
    )
