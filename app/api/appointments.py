"""The two endpoints fixed by the brief.

Shapes are exactly as specified -- no extra required fields, no renames.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.agent.schemas import AppointmentCreate, AppointmentCreated, AppointmentOut
from app.db import repository
from app.db.session import get_session

router = APIRouter(tags=["appointments"])


@router.post("/appointments", response_model=AppointmentCreated, status_code=201)
def create_appointment(
    payload: AppointmentCreate,
    db: Session = Depends(get_session),
) -> AppointmentCreated:
    appointment, _created = repository.create_appointment(db, payload)
    return AppointmentCreated(appointment_id=appointment.appointment_id)


@router.get("/appointments", response_model=list[AppointmentOut])
def list_appointments(
    session_id: str | None = Query(default=None, description="Filter to one chat session"),
    db: Session = Depends(get_session),
) -> list[AppointmentOut]:
    return [
        AppointmentOut(
            appointment_id=a.appointment_id,
            patient_name=a.patient_name,
            department=a.department,
            visit_date=a.visit_date,
        )
        for a in repository.list_appointments(db, session_id=session_id)
    ]
