"""SQLAlchemy models. Postgres in Docker, SQLite in tests."""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import Date, DateTime, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Appointment(Base):
    __tablename__ = "appointments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    appointment_id: Mapped[str] = mapped_column(String(40), unique=True, index=True)
    patient_name: Mapped[str] = mapped_column(String(120))
    department: Mapped[str] = mapped_column(String(60), index=True)
    visit_date: Mapped[date] = mapped_column(Date)
    summary: Mapped[str] = mapped_column(Text)
    session_id: Mapped[str | None] = mapped_column(String(64), index=True, default=None)

    # Booking is the one irreversible action here. The key makes a repeated
    # tool call, a client retry or a double "yes" return the SAME appointment
    # instead of creating a second one.
    idempotency_key: Mapped[str | None] = mapped_column(String(64), unique=True, default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SymptomRecord(Base):
    """The per-department ledger. Summaries are built from rows of this table
    filtered by department -- never from the conversation transcript."""

    __tablename__ = "symptom_records"
    __table_args__ = (
        Index("ix_symptom_session_dept", "session_id", "department"),
        UniqueConstraint("session_id", "department", "symptom", name="uq_symptom_once"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64))
    department: Mapped[str] = mapped_column(String(60))
    symptom: Mapped[str] = mapped_column(String(300))
    duration_days: Mapped[int | None] = mapped_column(Integer, default=None)
    severity: Mapped[str] = mapped_column(String(20), default="unknown")
    notes: Mapped[str | None] = mapped_column(String(500), default=None)
    # Soft retraction: the patient can say "actually that stopped". We keep the
    # row for the audit trail but exclude it from summaries.
    retracted: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
