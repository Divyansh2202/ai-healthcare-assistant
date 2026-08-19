"""In-process metrics.

This is the primary observability surface and it deliberately has no external
dependency: the brief accepts "logs, API responses, or a simple dashboard", so
the numbers must be visible even when no tracing backend is configured.
Langfuse sits on top of this, not underneath it.

A bounded deque, not a time-series database -- this is a single-process
take-home, and saying so is more honest than pretending otherwise.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

MAX_RECORDS = 500


@dataclass(slots=True)
class TurnRecord:
    timestamp: str
    session_id: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    thoughts_tokens: int
    total_tokens: int
    ttft_ms: float | None
    latency_ms: float
    steps: int
    tool_calls: int
    estimated_cost_usd: float
    guardrails_triggered: list[str] = field(default_factory=list)


class MetricsStore:
    def __init__(self, maxlen: int = MAX_RECORDS) -> None:
        self._records: deque[TurnRecord] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    @staticmethod
    def _pseudonymise(session_id: str) -> str:
        """A session id is effectively the bearer token for a conversation:
        anyone holding one can POST /chat with it and read or continue that
        patient's session. Metrics are meant to be widely readable, so only a
        stable one-way digest is stored -- enough to correlate turns, useless
        for hijacking."""
        return "s_" + hashlib.sha256(session_id.encode()).hexdigest()[:12]

    def record(self, session_id: str, metrics: dict[str, Any]) -> None:
        entry = TurnRecord(
            timestamp=datetime.now(UTC).isoformat(),
            session_id=self._pseudonymise(session_id),
            model=metrics.get("model", ""),
            input_tokens=metrics.get("input_tokens", 0),
            output_tokens=metrics.get("output_tokens", 0),
            cached_tokens=metrics.get("cached_tokens", 0),
            thoughts_tokens=metrics.get("thoughts_tokens", 0),
            total_tokens=metrics.get("total_tokens", 0),
            ttft_ms=metrics.get("ttft_ms"),
            latency_ms=metrics.get("latency_ms", 0.0),
            steps=metrics.get("steps", 0),
            tool_calls=metrics.get("tool_calls", 0),
            estimated_cost_usd=metrics.get("estimated_cost_usd", 0.0),
            guardrails_triggered=metrics.get("guardrails_triggered", []),
        )
        with self._lock:
            self._records.append(entry)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in list(self._records)[-limit:]][::-1]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._records)

        if not records:
            return {"turns": 0, "note": "No turns recorded yet."}

        latencies = [r.latency_ms for r in records]
        ttfts = [r.ttft_ms for r in records if r.ttft_ms is not None]
        guardrail_counts: dict[str, int] = {}
        for record in records:
            for trigger in record.guardrails_triggered:
                key = trigger.split(":")[0]
                guardrail_counts[key] = guardrail_counts.get(key, 0) + 1

        total_input = sum(r.input_tokens for r in records)
        total_cached = sum(r.cached_tokens for r in records)

        return {
            "turns": len(records),
            "tokens": {
                "input": total_input,
                "output": sum(r.output_tokens for r in records),
                "cached": total_cached,
                "thoughts": sum(r.thoughts_tokens for r in records),
                "total": sum(r.total_tokens for r in records),
                "cache_hit_rate": round(total_cached / total_input, 4) if total_input else 0.0,
            },
            "latency_ms": _distribution(latencies),
            "ttft_ms": _distribution(ttfts) if ttfts else None,
            "cost_usd": {
                "total": round(sum(r.estimated_cost_usd for r in records), 6),
                "mean_per_turn": round(
                    sum(r.estimated_cost_usd for r in records) / len(records), 6
                ),
            },
            "agent": {
                "mean_steps": round(statistics.fmean(r.steps for r in records), 2),
                "mean_tool_calls": round(statistics.fmean(r.tool_calls for r in records), 2),
            },
            "guardrails_triggered": guardrail_counts,
        }


def _percentile(ordered: list[float], fraction: float) -> float:
    """Nearest-rank percentile.

    The obvious `int(len * 0.95) - 1` is wrong for small samples: with two
    values it evaluates to index 0 and reports the MINIMUM as p95. That is
    exactly what the dashboard showed -- p95 of 0 next to a max of 17,757.
    """
    if not ordered:
        return 0.0
    rank = math.ceil(fraction * len(ordered))
    index = min(max(rank - 1, 0), len(ordered) - 1)
    return ordered[index]


def _distribution(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(ordered), 2),
        "p50": round(_percentile(ordered, 0.50), 2),
        "p95": round(_percentile(ordered, 0.95), 2),
        "max": round(ordered[-1], 2),
    }


metrics_store = MetricsStore()
