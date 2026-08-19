"""Tool declarations and dispatch.

The trust boundary lives here. The model PROPOSES a name and arguments; this
module validates them against a pydantic model and decides whether to execute.
Nothing the model emits reaches a side effect without passing validate_and_run.

Design notes:
- Schemas are written out literally, not derived from pydantic. Deriving them
  was tried and reverted: Gemini accepts only a subset of JSON Schema, so
  pydantic's output needs a translation layer (it hoists enums into `$defs` and
  refers to them with `$ref`, which Gemini does not resolve). That layer cost
  more lines than the literals it replaced and is a real failure surface -- a
  dangling `$ref` silently broke doctor-summary generation here until a live
  booking exposed it. What is written below is exactly what the model receives.
  See docs/adr/0002.
- Categorical parameters are enums, which measurably cuts invented argument
  values -- a model will otherwise route to a department that does not exist.
- Tools return error strings to the model rather than raising. A failed tool
  should let the agent recover in-conversation, not 500 the request.
- book_appointment is the only irreversible action, and it refuses unless a
  matching proposal is already in working memory.
- Dispatch is async because booking awaits the summariser (an LLM call).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.agent.schemas import AppointmentCreate, Department, Severity, SymptomEntry
from app.agent.tool_defs import (
    BookAppointmentArgs,
    ListAppointmentsArgs,
    ProposeBookingArgs,
    RecordSymptomArgs,
    RetractSymptomArgs,
)
from app.db import repository
from app.memory import working

logger = logging.getLogger(__name__)

Summariser = Callable[[Department, list[Any]], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]        # exactly what Gemini receives
    args_model: type[BaseModel]       # validates what comes back
    handler: Callable[..., Any]
    is_async: bool = False


def _error(message: str) -> dict[str, Any]:
    """Errors go back to the model as data so it can recover mid-conversation."""
    return {"ok": False, "error": message}


# ------------------------------- handlers ----------------------------------

def _record_symptom(args: RecordSymptomArgs, *, db: Session, session_id: str, **_) -> dict:
    repository.record_symptom(db, session_id, SymptomEntry(
        symptom=args.symptom,
        department=args.department,
        duration_days=args.duration_days,
        severity=args.severity,
        notes=args.notes,
    ))
    working.update(session_id, active_department=args.department.value)
    return {"ok": True, "recorded": args.symptom, "department": args.department.value}


def _retract_symptom(args: RetractSymptomArgs, *, db: Session, session_id: str, **_) -> dict:
    removed = repository.retract_symptom(db, session_id, args.symptom)
    if removed == 0:
        return {"ok": True, "removed": 0, "note": "No recorded symptom matched that."}
    return {"ok": True, "removed": removed}


def _propose_booking(args: ProposeBookingArgs, *, db: Session, session_id: str,
                     turn: int, **_) -> dict:
    if not repository.ledger_for_department(db, session_id, args.department):
        return _error(
            f"No symptoms recorded for {args.department.value} yet. Call record_symptom first."
        )

    working.update(
        session_id,
        patient_name=args.patient_name,
        pending_booking={
            "department": args.department.value,
            "visit_date": args.visit_date.isoformat(),
            "patient_name": args.patient_name,
            "proposed_at_turn": turn,
        },
    )
    return {
        "ok": True,
        "proposed": True,
        "department": args.department.value,
        "visit_date": args.visit_date.isoformat(),
        "next": "Ask the patient to confirm, then call book_appointment.",
    }


async def _book_appointment(args: BookAppointmentArgs, *, db: Session, session_id: str,
                            summariser: Summariser, **_) -> dict:
    """The only irreversible action. Refuses without a matching proposal --
    the confirmation gate is enforced here, not in the prompt."""
    memory = working.load(session_id)
    pending = memory.pending_booking
    if not pending:
        return _error(
            "Nothing has been proposed yet. Call propose_booking and get the "
            "patient's agreement first."
        )
    if pending["department"] != args.department.value:
        return _error(
            f"The pending proposal is for {pending['department']}, not "
            f"{args.department.value}. Call propose_booking for this department first."
        )

    entries = repository.ledger_for_department(db, session_id, args.department)
    if not entries:
        return _error(f"No symptoms recorded for {args.department.value}.")

    # Built from THIS department's ledger only -- never the transcript -- so one
    # doctor never receives another department's history.
    summary_text = await summariser(args.department, entries)

    payload = AppointmentCreate(
        patient_name=pending["patient_name"],
        department=args.department.value,
        visit_date=date.fromisoformat(pending["visit_date"]),
        summary=summary_text,
    )
    key = repository.booking_idempotency_key(session_id, args.department.value, payload.visit_date)
    appointment, created = repository.create_appointment(
        db, payload, session_id=session_id, idempotency_key=key
    )

    booked = list(memory.booked_departments)
    if args.department.value not in booked:
        booked.append(args.department.value)
    working.update(session_id, pending_booking=None, booked_departments=booked)

    return {
        "ok": True,
        "appointment_id": appointment.appointment_id,
        "department": args.department.value,
        "visit_date": payload.visit_date.isoformat(),
        "already_existed": not created,
    }


def _list_appointments(args: ListAppointmentsArgs, *, db: Session, session_id: str, **_) -> dict:
    rows = repository.list_appointments(db, session_id=session_id)
    return {
        "ok": True,
        "appointments": [
            {"appointment_id": r.appointment_id, "department": r.department,
             "visit_date": r.visit_date.isoformat()}
            for r in rows
        ],
    }


# ------------------------------- registry ----------------------------------

_DEPARTMENTS = [d.value for d in Department]
_SEVERITIES = [s.value for s in Severity]



TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="record_symptom",
        description=(
            "Record one symptom the patient has described, routed to the department that "
            "treats it. Call this as soon as a symptom is clear enough to route -- do not "
            "wait until the end of the conversation. Call it once per distinct symptom. "
            "Do NOT use this to record the patient's name, questions they ask, or "
            "medication they mention taking."
        ),
        parameters={
            "type": "object",
            "properties": {
                "symptom": {
                    "type": "string",
                    "description": "The symptom in the patient's own words, e.g. 'ringing in both ears'.",
                },
                "department": {
                    "type": "string",
                    "enum": _DEPARTMENTS,
                    "description": "The department that treats this symptom.",
                },
                "duration_days": {
                    "type": "integer",
                    "description": "Roughly how many days it has lasted. Omit if the patient has not said.",
                },
                "severity": {
                    "type": "string",
                    "enum": _SEVERITIES,
                    "description": "How much it affects them. Use 'unknown' if not established.",
                },
                "notes": {
                    "type": "string",
                    "description": "Any qualifier the patient gave: triggers, timing, what makes it worse.",
                },
            },
            "required": ["symptom", "department"],
        },
        args_model=RecordSymptomArgs,
        handler=_record_symptom,
    ),
    ToolSpec(
        name="retract_symptom",
        description=(
            "Remove a symptom the patient says is no longer relevant, or that you recorded "
            "by mistake, e.g. 'actually the headaches stopped last month'. Do NOT use this "
            "to change a symptom's severity or duration -- call record_symptom again for that."
        ),
        parameters={
            "type": "object",
            "properties": {
                "symptom": {
                    "type": "string",
                    "description": "Words identifying the symptom to remove, e.g. 'headaches'.",
                },
            },
            "required": ["symptom"],
        },
        args_model=RetractSymptomArgs,
        handler=_retract_symptom,
    ),
    ToolSpec(
        name="propose_booking",
        description=(
            "Propose an appointment to the patient. This does NOT book anything -- it "
            "prepares a booking for the patient to confirm. Always call this before "
            "book_appointment. You need the patient's name and at least one recorded "
            "symptom for the department first."
        ),
        parameters={
            "type": "object",
            "properties": {
                "department": {
                    "type": "string",
                    "enum": _DEPARTMENTS,
                    "description": "Department to book.",
                },
                "visit_date": {
                    "type": "string",
                    "description": "Date as YYYY-MM-DD. Must be today or later. Compute it from today's date given in your instructions.",
                },
                "patient_name": {
                    "type": "string",
                    "description": "The patient's full name as they gave it.",
                },
            },
            "required": ["department", "visit_date", "patient_name"],
        },
        args_model=ProposeBookingArgs,
        handler=_propose_booking,
    ),
    ToolSpec(
        name="book_appointment",
        description=(
            "Confirm and create the appointment the patient has just agreed to. Only call "
            "this AFTER propose_booking and AFTER the patient has clearly agreed. Do NOT "
            "call it speculatively or to check whether booking would work."
        ),
        parameters={
            "type": "object",
            "properties": {
                "department": {
                    "type": "string",
                    "enum": _DEPARTMENTS,
                    "description": "The department from the proposal the patient agreed to.",
                },
            },
            "required": ["department"],
        },
        args_model=BookAppointmentArgs,
        handler=_book_appointment,
        is_async=True,
    ),
    ToolSpec(
        name="list_appointments",
        description=(
            "List appointments already booked in this conversation. Use when the patient "
            "asks what has been booked. Do NOT use it to check whether a booking "
            "succeeded -- book_appointment already tells you."
        ),
        parameters={"type": "object", "properties": {}},
        args_model=ListAppointmentsArgs,
        handler=_list_appointments,
    ),
)

_BY_NAME = {spec.name: spec for spec in TOOLS}


# Enum values come from the source enums, so the closed sets cannot drift from
# app/agent/schemas.py even though the schemas themselves are literal.
def tool_declarations() -> list[dict[str, Any]]:
    """Gemini FunctionDeclarations. Part of the cached prefix, so this must stay
    byte-stable across requests."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        for spec in TOOLS
    ]


# pydantic's default messages describe what is wrong but not what to send
# instead. The model has to be able to correct itself from this string, so the
# expected format is appended for the error types where it is not obvious.
_RECOVERY_HINT = {
    "date_parsing": "Use YYYY-MM-DD.",
    "date_from_datetime_parsing": "Use YYYY-MM-DD.",
    "enum": "Choose exactly one of the listed values.",
    "extra_forbidden": "Remove arguments that are not in the tool's schema.",
    "missing": "This argument is required.",
}


def _describe_validation_error(exc: ValidationError) -> str:
    """Turn pydantic's report into something the model can act on."""
    parts = []
    for err in exc.errors()[:4]:
        field = ".".join(str(p) for p in err["loc"]) or "argument"
        message = err["msg"]
        hint = _RECOVERY_HINT.get(err["type"])
        parts.append(f"{field}: {message}" + (f" {hint}" if hint else ""))
    return "; ".join(parts)


async def validate_and_run(
    name: str,
    args: dict[str, Any],
    *,
    db: Session,
    session_id: str,
    turn: int,
    summariser: Summariser,
) -> dict[str, Any]:
    """The single gate between a model proposal and any side effect."""
    spec = _BY_NAME.get(name)
    if spec is None:
        return _error(f"Unknown tool '{name}'. Available: {', '.join(_BY_NAME)}.")

    try:
        parsed = spec.args_model.model_validate(args)
    except ValidationError as exc:
        return _error(f"Invalid arguments for {name} -- {_describe_validation_error(exc)}")

    try:
        result = spec.handler(
            parsed, db=db, session_id=session_id, turn=turn, summariser=summariser
        )
        return await result if spec.is_async else result
    except Exception as exc:
        logger.exception("tool %s failed", name)
        return _error(f"{name} could not complete ({exc.__class__.__name__}).")
