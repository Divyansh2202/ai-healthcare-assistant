"""Chat endpoint.

Streams Server-Sent Events. Every response carries its own token/latency
numbers so observability is visible without any external dashboard.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from fastapi import APIRouter, Path
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.agent.loop import HealthcareAgent
from app.config import LLMConfig, settings
from app.db.session import db_session
from app.llm.gemini import GeminiProvider
from app.memory import working
from app.observability import tracing
from app.observability.metrics import metrics_store

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


# Server-issued session ids only. Without this a caller could pass
# session_id="1" or "test" and land in someone else's conversation by
# collision rather than by guessing 48 bits of entropy.
SESSION_ID_PATTERN = r"^sess_[0-9a-f]{12}$"

# Ceiling on per-request overrides. The brief requires runtime configuration,
# but an unbounded max_output_tokens is a cost-amplification lever for anyone
# who can reach the endpoint.
MAX_OVERRIDE_OUTPUT_TOKENS = 4096


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)
    # Runtime LLM configuration, per the brief. Any subset may be overridden.
    llm: dict[str, Any] | None = None


def _resolve_config(overrides: dict[str, Any] | None) -> LLMConfig:
    base = settings.default_llm_config().model_dump()
    if overrides:
        base.update({k: v for k, v in overrides.items() if v is not None})
    config = LLMConfig(**base)
    config.max_output_tokens = min(config.max_output_tokens, MAX_OVERRIDE_OUTPUT_TOKENS)
    return config


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _classify_failure(exc: Exception) -> dict[str, Any]:
    """Turn a provider exception into something a patient can act on.

    "Something went wrong on our side" is the wrong answer for a rate limit:
    it is not our side, it is not permanent, and it tells the person nothing
    about whether to wait or give up. Provider text is never echoed to the
    patient -- it can contain project ids and quota internals -- but it is
    logged in full.
    """
    text = str(exc)

    if "RESOURCE_EXHAUSTED" in text or "429" in text:
        retry_after = None
        match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)", text)
        if match:
            retry_after = int(match.group(1))
        wait = f" Try again in about {retry_after} seconds." if retry_after else " Try again shortly."
        return {
            "message": "The assistant is busy right now and has hit its request limit."
                       + wait,
            "reason": "rate_limited",
            "retry_after_seconds": retry_after,
            "retryable": True,
        }

    if "UNAVAILABLE" in text or "503" in text:
        return {
            "message": "The assistant is temporarily unavailable. Please try again in a moment.",
            "reason": "upstream_unavailable",
            "retryable": True,
        }

    if "API_KEY_INVALID" in text or "PERMISSION_DENIED" in text or "401" in text or "403" in text:
        # Operator error, not the patient's. Say so without leaking the key.
        return {
            "message": "The assistant is not configured correctly. Please contact support.",
            "reason": "misconfigured",
            "retryable": False,
        }

    return {
        "message": "Something went wrong handling that. Please try again.",
        "reason": "internal_error",
        "retryable": True,
    }


@router.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    session_id = request.session_id or f"sess_{uuid.uuid4().hex[:12]}"
    config = _resolve_config(request.llm)
    agent = HealthcareAgent(GeminiProvider())

    async def stream():
        yield _sse("session", {"session_id": session_id, "model": config.model})

        answer_parts: list[str] = []
        final_metrics: dict[str, Any] = {}

        # The DB session is opened INSIDE the generator rather than injected as
        # a FastAPI dependency. A `yield` dependency is torn down when the
        # response finishes, which for a StreamingResponse is a different
        # moment from when this generator stops -- and if the client
        # disconnects mid-stream the generator may never resume to release it.
        # Owning the session here ties its lifetime to the work that uses it,
        # and `finally` guarantees release on disconnect.
        with db_session() as db:
            patient_name = working.load(session_id).patient_name
            with tracing.trace_turn(session_id, request.message, patient_name) as span:
                try:
                    async for event in agent.run_turn(
                        db=db, session_id=session_id,
                        user_message=request.message, config=config,
                    ):
                        if event.type == "text":
                            answer_parts.append(event.data.get("delta", ""))
                        elif event.type == "done":
                            final_metrics = event.data.get("metrics", {})
                        yield _sse(event.type, event.data)
                except Exception as exc:
                    # Full detail to the log, an actionable summary to the patient.
                    logger.exception("chat turn failed for session %s", session_id)
                    yield _sse("error", _classify_failure(exc))
                    return
                finally:
                    # Commit whatever the tools already did, even if the client
                    # hung up mid-answer: a booked appointment must not be lost
                    # because the browser closed.
                    db.commit()

                answer = "".join(answer_parts)
                tracing.record_turn(
                    span, final_metrics, answer, working.load(session_id).patient_name
                )

        if final_metrics:
            metrics_store.record(session_id, final_metrics)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/chat/{session_id}", tags=["chat"])
def reset_session(session_id: str = Path(pattern=SESSION_ID_PATTERN)) -> dict[str, str]:
    """Clear conversational state. Booked appointments are NOT deleted."""
    from app.memory import history

    working.clear(session_id)
    history.clear(session_id)
    return {"status": "cleared", "session_id": session_id}
