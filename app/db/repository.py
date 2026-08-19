"""Data access. All appointment and ledger writes go through here."""

from __future__ import annotations

import hashlib
import uuid
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.schemas import AppointmentCreate, Department, SymptomEntry
from app.db.models import Appointment, SymptomRecord


def booking_idempotency_key(session_id: str, department: str, visit_date: date) -> str:
    """Stable across process restarts (sha256, not the salted built-in hash()).

    Scope is one booking intent: this session, this department, this date. Two
    ENT visits on different dates are legitimately different appointments.
    """
    raw = f"{session_id}|{department}|{visit_date.isoformat()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


# ------------------------------ appointments -------------------------------

def create_appointment(
    db: Session,
    payload: AppointmentCreate,
    *,
    session_id: str | None = None,
    idempotency_key: str | None = None,
) -> tuple[Appointment, bool]:
    """Returns (appointment, created). `created` is False on a duplicate."""
    if idempotency_key:
        existing = db.scalar(
            select(Appointment).where(Appointment.idempotency_key == idempotency_key)
        )
        if existing is not None:
            return existing, False

    appointment = Appointment(
        appointment_id=f"apt_{uuid.uuid4().hex[:12]}",
        patient_name=payload.patient_name,
        department=payload.department,
        visit_date=payload.visit_date,
        summary=payload.summary,
        session_id=session_id,
        idempotency_key=idempotency_key,
    )
    db.add(appointment)
    db.flush()
    return appointment, True


def list_appointments(db: Session, *, session_id: str | None = None) -> list[Appointment]:
    stmt = select(Appointment).order_by(Appointment.created_at.desc())
    if session_id:
        stmt = stmt.where(Appointment.session_id == session_id)
    return list(db.scalars(stmt))


# -------------------------------- ledger -----------------------------------

def record_symptom(db: Session, session_id: str, entry: SymptomEntry) -> SymptomRecord:
    """Upsert by (session, department, symptom) so a model that re-reports the
    same symptom updates it rather than duplicating the ledger."""
    existing = db.scalar(
        select(SymptomRecord).where(
            SymptomRecord.session_id == session_id,
            SymptomRecord.department == entry.department.value,
            SymptomRecord.symptom == entry.symptom,
        )
    )
    if existing is not None:
        existing.duration_days = entry.duration_days
        existing.severity = entry.severity.value
        existing.notes = entry.notes
        existing.retracted = False
        db.flush()
        return existing

    record = SymptomRecord(
        session_id=session_id,
        department=entry.department.value,
        symptom=entry.symptom,
        duration_days=entry.duration_days,
        severity=entry.severity.value,
        notes=entry.notes,
    )
    db.add(record)
    db.flush()
    return record


def retract_symptom(db: Session, session_id: str, symptom_fragment: str) -> int:
    """The patient changed their mind ("the headaches stopped"). Retracted rows
    stay for the audit trail but are excluded from every summary."""
    rows = list(
        db.scalars(
            select(SymptomRecord).where(
                SymptomRecord.session_id == session_id,
                SymptomRecord.retracted.is_(False),
            )
        )
    )
    needle = symptom_fragment.strip().lower()
    hit = 0
    for row in rows:
        if needle and needle in row.symptom.lower():
            row.retracted = True
            hit += 1
    db.flush()
    return hit


def ledger_for_department(
    db: Session, session_id: str, department: Department
) -> list[SymptomRecord]:
    """The ONLY input to a doctor summary. Scoped to one department so the ENT
    doctor never receives neurological history."""
    return list(
        db.scalars(
            select(SymptomRecord)
            .where(
                SymptomRecord.session_id == session_id,
                SymptomRecord.department == department.value,
                SymptomRecord.retracted.is_(False),
            )
            .order_by(SymptomRecord.created_at)
        )
    )


def departments_in_session(db: Session, session_id: str) -> list[str]:
    return list(
        db.scalars(
            select(SymptomRecord.department)
            .where(
                SymptomRecord.session_id == session_id,
                SymptomRecord.retracted.is_(False),
            )
            .distinct()
        )
    )
