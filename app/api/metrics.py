"""Observability endpoints. No external dependency: this is the surface the
brief's observability requirement is satisfied by."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from app.config import settings
from app.observability.metrics import metrics_store

router = APIRouter(tags=["observability"])


@router.get("/metrics")
def metrics() -> dict[str, Any]:
    return {
        "config": {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "max_output_tokens": settings.llm_max_output_tokens,
            "max_agent_steps": settings.max_agent_steps,
            "tracing_enabled": settings.tracing_enabled,
        },
        "summary": metrics_store.summary(),
    }


@router.get("/metrics/turns")
def recent_turns(limit: int = Query(default=20, ge=1, le=200)) -> list[dict[str, Any]]:
    """Per-turn detail: tokens, TTFT, latency, cost, guardrails fired."""
    return metrics_store.recent(limit)
