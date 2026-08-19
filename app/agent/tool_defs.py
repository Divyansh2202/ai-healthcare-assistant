"""Tool argument models.

One pydantic model per tool. These are the single source of truth: the schema
Gemini receives is derived from them, and the handler receives a validated
instance of the same model. A parameter cannot be renamed in one place and not
the other.

Field descriptions are written FOR THE MODEL, not for a human reader. Negative
guidance ("do NOT use this for X") measurably improves tool-selection accuracy
more than a longer positive description does.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from app.agent.schemas import Department, Severity

MAX_BOOKING_DAYS_AHEAD = 365


def _coerce_department(value: object) -> object:
    """Models emit 'ent', 'ENT ' or 'general medicine'. Accept those rather
    than bouncing the call over whitespace or case."""
    if isinstance(value, str):
        needle = value.strip().casefold()
        for department in Department:
            if department.value.casefold() == needle:
                return department.value
    return value


DepartmentField = Annotated[Department, BeforeValidator(_coerce_department)]


class _Args(BaseModel):
    # Unknown arguments are a signal the model misunderstood the tool, not
    # something to silently drop.
    model_config = ConfigDict(extra="forbid", use_enum_values=False)


class RecordSymptomArgs(_Args):
    symptom: str = Field(
        min_length=1, max_length=300,
        description="The symptom in the patient's own words, e.g. 'ringing in both ears'.",
    )
    department: DepartmentField = Field(description="The department that treats this symptom.")
    duration_days: int | None = Field(
        default=None, ge=0, le=36500,
        description="Roughly how many days it has lasted. Omit if the patient has not said.",
    )
    severity: Severity = Field(
        default=Severity.UNKNOWN,
        description="How much it affects them. Use 'unknown' if not established.",
    )
    notes: str | None = Field(
        default=None, max_length=500,
        description="Any qualifier the patient gave: triggers, timing, what makes it worse.",
    )


class RetractSymptomArgs(_Args):
    symptom: str = Field(
        min_length=1, max_length=300,
        description="Words identifying the symptom to remove, e.g. 'headaches'.",
    )


class ProposeBookingArgs(_Args):
    department: DepartmentField = Field(description="Department to book.")
    visit_date: date = Field(
        description="Date as YYYY-MM-DD. Must be today or later. Compute it from "
                    "today's date given in your instructions.",
    )
    patient_name: str = Field(
        min_length=2, max_length=120,
        description="The patient's full name as they gave it.",
    )

    @field_validator("visit_date")
    @classmethod
    def _must_be_bookable(cls, value: date) -> date:
        today = date.today()
        if value < today:
            raise ValueError(f"{value} is in the past. Today is {today}.")
        if value > today + timedelta(days=MAX_BOOKING_DAYS_AHEAD):
            raise ValueError(f"{value} is more than a year away.")
        return value


class BookAppointmentArgs(_Args):
    department: DepartmentField = Field(
        description="The department from the proposal the patient agreed to."
    )


class ListAppointmentsArgs(_Args):
    pass
