"""Working memory: the small, structured facts the agent needs mid-conversation.

Deliberately a fixed schema, not a free-form scratchpad. Two of these fields do
real work:

  pending_booking  is the confirmation gate. `propose_booking` writes it and
                   `book_appointment` refuses without it, so the gate is
                   enforced by application state rather than by asking the
                   model nicely.
  patient_name     is necessary PII: kept here for booking, scrubbed from
                   anything that leaves the process.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field

from app.config import settings
from app.memory.store import get_store

logger = logging.getLogger(__name__)

MAX_FIELD_CHARS = 300


@dataclass(slots=True)
class PendingBooking:
    department: str
    visit_date: str
    patient_name: str
    proposed_at_turn: int


@dataclass(slots=True)
class WorkingMemory:
    patient_name: str | None = None
    last_question_asked: str | None = None
    active_department: str | None = None
    pending_booking: dict | None = None
    turn_count: int = 0
    booked_departments: list[str] = field(default_factory=list)


def _key(session_id: str) -> str:
    return f"wm:{session_id}"


def _clip(value: str | None) -> str | None:
    if value is None:
        return None
    return value.replace("\n", " ").strip()[:MAX_FIELD_CHARS] or None


def load(session_id: str) -> WorkingMemory:
    raw = get_store().get(_key(session_id))
    if not raw:
        return WorkingMemory()
    try:
        return WorkingMemory(**json.loads(raw))
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("working memory unreadable for %s (%s); starting fresh", session_id, exc)
        return WorkingMemory()


def save(session_id: str, memory: WorkingMemory) -> None:
    memory.patient_name = _clip(memory.patient_name)
    memory.last_question_asked = _clip(memory.last_question_asked)
    get_store().set_with_ttl(
        _key(session_id), json.dumps(asdict(memory)), settings.working_memory_ttl_seconds
    )


def update(session_id: str, **changes) -> WorkingMemory:
    memory = load(session_id)
    for name, value in changes.items():
        setattr(memory, name, value)
    save(session_id, memory)
    return memory


def clear(session_id: str) -> None:
    get_store().delete(_key(session_id))
