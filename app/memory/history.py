"""Conversation history: the turns themselves.

Capped and TTL'd. An uncapped history is both a cost problem (every turn
re-sends the whole conversation) and a context-window problem. We keep the
newest messages and drop the oldest, which is the right trade here because the
durable facts already live in the symptom ledger -- history is only needed for
conversational coherence, not as the record of what the patient reported.

Trimming has to cut on a SAFE BOUNDARY. A naive `messages[-N:]` can start the
window on a tool response whose function call was just dropped, and Gemini
rejects a function_response with no preceding function_call. So the window is
pulled back to the nearest real user message.
"""

from __future__ import annotations

import json
import logging

from app.config import settings
from app.llm.base import Message, ToolCall
from app.memory.store import get_store

logger = logging.getLogger(__name__)


def _key(session_id: str) -> str:
    return f"hist:{session_id}"


def _to_dict(message: Message) -> dict:
    return {
        "role": message.role,
        "content": message.content,
        "tool_name": message.tool_name,
        "tool_response": message.tool_response,
        "tool_calls": [
            {
                "name": c.name,
                "args": c.args,
                # bytes are not JSON-serialisable; hex round-trips exactly.
                "thought_signature": c.thought_signature.hex() if c.thought_signature else None,
            }
            for c in message.tool_calls
        ],
    }


def _from_dict(raw: dict) -> Message:
    return Message(
        role=raw.get("role", "user"),
        content=raw.get("content", ""),
        tool_name=raw.get("tool_name"),
        tool_response=raw.get("tool_response"),
        tool_calls=[
            ToolCall(
                name=c["name"],
                args=c.get("args", {}),
                thought_signature=bytes.fromhex(c["thought_signature"])
                if c.get("thought_signature")
                else None,
            )
            for c in raw.get("tool_calls", [])
        ],
    )


def load(session_id: str) -> list[Message]:
    raw = get_store().get(_key(session_id))
    if not raw:
        return []
    try:
        return [_from_dict(item) for item in json.loads(raw)]
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        logger.warning("history unreadable for %s (%s); starting fresh", session_id, exc)
        return []


def _safe_window(messages: list[Message], limit: int) -> list[Message]:
    """The newest `limit` messages, pulled back to a clean boundary.

    A conversation sent to the model must never begin with a function response
    that has no matching call, nor with a model turn that answers a user message
    the model can no longer see. The nearest preceding real user message is the
    only safe place to cut.
    """
    if len(messages) <= limit:
        return messages

    cut = len(messages) - limit
    for index in range(cut, len(messages)):
        message = messages[index]
        if message.role == "user" and message.tool_name is None:
            return messages[index:]
    # No user message in the tail: keep the last exchange rather than sending
    # something malformed.
    return [m for m in messages[cut:] if m.role != "tool"]


def save(session_id: str, messages: list[Message]) -> None:
    trimmed = _safe_window(messages, settings.history_max_messages)
    get_store().set_with_ttl(
        _key(session_id),
        json.dumps([_to_dict(m) for m in trimmed]),
        settings.working_memory_ttl_seconds,
    )


def append(session_id: str, *messages: Message) -> list[Message]:
    history = load(session_id)
    history.extend(messages)
    save(session_id, history)
    return history


def clear(session_id: str) -> None:
    get_store().delete(_key(session_id))
