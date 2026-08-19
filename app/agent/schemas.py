"""Domain shapes. These are the contract between the model, the API and the DB."""

from __future__ import annotations

import enum
from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class Department(enum.StrEnum):
    """Closed set. The model gets this as an enum on every tool parameter, and
    the server re-validates -- an LLM will happily invent 'Gastroenterology'."""

    ENT = "ENT"
    NEUROLOGY = "Neurology"
    ORTHOPEDICS = "Orthopedics"
    CARDIOLOGY = "Cardiology"
    DERMATOLOGY = "Dermatology"
    GASTROENTEROLOGY = "Gastroenterology"
    PULMONOLOGY = "Pulmonology"
    OPHTHALMOLOGY = "Ophthalmology"
    GENERAL = "General Medicine"   # deliberate fallback, never an error to the user


class Severity(enum.StrEnum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    UNKNOWN = "unknown"


class SymptomEntry(BaseModel):
    """One recorded symptom. The ledger is a list of these per department, and
    it -- never the raw transcript -- is what a doctor summary is built from."""

    model_config = ConfigDict(extra="forbid")

    symptom: str = Field(min_length=1, max_length=300)
    department: Department
    duration_days: int | None = Field(default=None, ge=0, le=36500)
    severity: Severity = Severity.UNKNOWN
    notes: str | None = Field(default=None, max_length=500)


class DoctorSummary(BaseModel):
    """Structured output for the doctor-facing summary.

    Generated per department from that department's ledger slice only, so the
    ENT summary cannot contain neurological complaints.
    """

    model_config = ConfigDict(extra="forbid")

    chief_complaint: str = Field(min_length=1, max_length=200)
    history: str = Field(min_length=1, max_length=1200)
    reported_duration: str = Field(max_length=100)
    reported_severity: Severity
    relevant_negatives: list[str] = Field(default_factory=list, max_length=10)
    suggested_questions: list[str] = Field(default_factory=list, max_length=6)

    @staticmethod
    def response_schema() -> dict:
        """Schema for the provider's structured-output mode.

        Written out explicitly rather than derived from model_json_schema():
        pydantic hoists the Severity enum into $defs and references it with
        $ref, which Gemini's response_schema does not resolve. Stripping $defs
        leaves a dangling reference and the call fails at runtime -- which it
        did, silently falling back to plain text until a live booking exposed it.
        """
        return {
            "type": "object",
            "properties": {
                "chief_complaint": {"type": "string"},
                "history": {"type": "string"},
                "reported_duration": {"type": "string"},
                "reported_severity": {
                    "type": "string",
                    "enum": [s.value for s in Severity],
                },
                "relevant_negatives": {"type": "array", "items": {"type": "string"}},
                "suggested_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "chief_complaint",
                "history",
                "reported_duration",
                "reported_severity",
            ],
        }

    def to_summary_text(self) -> str:
        parts = [
            f"Chief complaint: {self.chief_complaint}",
            f"History: {self.history}",
            f"Duration: {self.reported_duration}",
            f"Reported severity: {self.reported_severity.value}",
        ]
        if self.relevant_negatives:
            parts.append("Patient denies: " + "; ".join(self.relevant_negatives))
        if self.suggested_questions:
            parts.append("Suggested questions: " + "; ".join(self.suggested_questions))
        return "\n".join(parts)


# ----------------------------- API contracts -------------------------------
# Shapes fixed by the brief. Do not add required fields.

class AppointmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_name: str = Field(min_length=1, max_length=120)
    department: str = Field(min_length=1, max_length=60)
    visit_date: date
    summary: str = Field(min_length=1, max_length=4000)


class AppointmentCreated(BaseModel):
    appointment_id: str


class AppointmentOut(BaseModel):
    appointment_id: str
    patient_name: str
    department: str
    visit_date: date
