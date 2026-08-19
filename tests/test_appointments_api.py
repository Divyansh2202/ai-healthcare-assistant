"""The two endpoints from the brief, plus the idempotency the agent relies on."""

from __future__ import annotations

from datetime import date

from app.agent.schemas import AppointmentCreate, Department, Severity, SymptomEntry
from app.db import repository

PAYLOAD = {
    "patient_name": "John Doe",
    "department": "ENT",
    "visit_date": "2026-07-01",
    "summary": "Patient reports ringing in ears for 3 days.",
}


def test_create_appointment_returns_id(client):
    r = client.post("/appointments", json=PAYLOAD)
    assert r.status_code == 201, r.text
    body = r.json()
    assert set(body) == {"appointment_id"}
    assert body["appointment_id"].startswith("apt_")


def test_list_appointments_shape_matches_brief(client):
    client.post("/appointments", json=PAYLOAD)
    r = client.get("/appointments")
    assert r.status_code == 200
    row = r.json()[0]
    assert set(row) == {"appointment_id", "patient_name", "department", "visit_date"}
    assert row["visit_date"] == "2026-07-01"
    assert "summary" not in row, "list must not leak the clinical summary"


def test_invalid_payload_rejected(client):
    assert client.post("/appointments", json={"patient_name": "X"}).status_code == 422
    assert client.post("/appointments", json={**PAYLOAD, "visit_date": "nonsense"}).status_code == 422
    assert client.post("/appointments", json={**PAYLOAD, "patient_name": ""}).status_code == 422


def test_idempotency_key_prevents_duplicate_booking(db):
    payload = AppointmentCreate(**PAYLOAD)
    key = repository.booking_idempotency_key("sess-1", "ENT", date(2026, 7, 1))

    first, created_first = repository.create_appointment(db, payload, session_id="sess-1", idempotency_key=key)
    second, created_second = repository.create_appointment(db, payload, session_id="sess-1", idempotency_key=key)

    assert created_first is True
    assert created_second is False
    assert first.appointment_id == second.appointment_id
    assert len(repository.list_appointments(db)) == 1


def test_same_department_different_date_is_a_new_appointment(db):
    payload = AppointmentCreate(**PAYLOAD)
    k1 = repository.booking_idempotency_key("sess-1", "ENT", date(2026, 7, 1))
    k2 = repository.booking_idempotency_key("sess-1", "ENT", date(2026, 7, 8))

    repository.create_appointment(db, payload, session_id="sess-1", idempotency_key=k1)
    repository.create_appointment(db, payload, session_id="sess-1", idempotency_key=k2)

    assert len(repository.list_appointments(db)) == 2


def test_ledger_is_scoped_per_department(db):
    """The load-bearing test: an ENT summary must never see neuro symptoms."""
    repository.record_symptom(db, "s1", SymptomEntry(
        symptom="ringing in both ears", department=Department.ENT,
        duration_days=3, severity=Severity.MODERATE))
    repository.record_symptom(db, "s1", SymptomEntry(
        symptom="recurring headaches", department=Department.NEUROLOGY,
        duration_days=30, severity=Severity.SEVERE))

    ent = repository.ledger_for_department(db, "s1", Department.ENT)
    neuro = repository.ledger_for_department(db, "s1", Department.NEUROLOGY)

    assert [r.symptom for r in ent] == ["ringing in both ears"]
    assert [r.symptom for r in neuro] == ["recurring headaches"]
    assert sorted(repository.departments_in_session(db, "s1")) == ["ENT", "Neurology"]


def test_repeated_symptom_updates_instead_of_duplicating(db):
    for severity in (Severity.MILD, Severity.SEVERE):
        repository.record_symptom(db, "s1", SymptomEntry(
            symptom="ringing in both ears", department=Department.ENT, severity=severity))

    rows = repository.ledger_for_department(db, "s1", Department.ENT)
    assert len(rows) == 1
    assert rows[0].severity == "severe"


def test_retracted_symptoms_are_excluded_from_the_ledger(db):
    """'Actually the headaches stopped' must not reach the doctor."""
    repository.record_symptom(db, "s1", SymptomEntry(
        symptom="recurring headaches", department=Department.NEUROLOGY))
    repository.record_symptom(db, "s1", SymptomEntry(
        symptom="dizziness", department=Department.NEUROLOGY))

    assert repository.retract_symptom(db, "s1", "headaches") == 1

    rows = repository.ledger_for_department(db, "s1", Department.NEUROLOGY)
    assert [r.symptom for r in rows] == ["dizziness"]
