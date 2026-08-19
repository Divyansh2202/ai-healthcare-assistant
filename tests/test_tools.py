"""Tool-level behaviour: the trust boundary, the confirmation gate, and the
per-department scoping that the whole design rests on."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.agent.tools import validate_and_run
from app.db import repository
from app.memory import working
from app.memory.store import reset_store_for_tests

SESSION = "sess-test"
TOMORROW = (date.today() + timedelta(days=7)).isoformat()


async def fake_summariser(department, entries):
    """Stand-in for the LLM summariser: proves scoping without a network call."""
    return f"[{department.value}] " + "; ".join(e.symptom for e in entries)


@pytest.fixture(autouse=True)
def _clean_memory():
    reset_store_for_tests()
    yield


async def run(name, args, db, turn=1):
    return await validate_and_run(
        name, args, db=db, session_id=SESSION, turn=turn, summariser=fake_summariser
    )


async def record(db, symptom, department, **kw):
    return await run("record_symptom", {"symptom": symptom, "department": department, **kw}, db)


# ------------------------------ validation ---------------------------------

async def test_unknown_tool_is_refused(db):
    assert (await run("drop_database", {}, db))["ok"] is False


async def test_invented_department_is_rejected_with_the_valid_list(db):
    result = await record(db, "stomach ache", "Gastroenterology ")   # valid, whitespace tolerated
    assert result["ok"] is True

    bad = await record(db, "stomach ache", "Proctology")             # not a real department here
    assert bad["ok"] is False
    assert "ENT" in bad["error"]


async def test_tool_failure_returns_an_error_not_an_exception(db):
    result = await record(db, "", "ENT")            # empty symptom fails validation
    assert result["ok"] is False
    assert "error" in result


# --------------------------- confirmation gate -----------------------------

async def test_booking_without_a_proposal_is_refused(db):
    await record(db, "ringing in ears", "ENT")
    result = await run("book_appointment", {"department": "ENT"}, db)
    assert result["ok"] is False
    assert "propose_booking" in result["error"]
    assert repository.list_appointments(db) == []


async def test_booking_a_different_department_than_proposed_is_refused(db):
    await record(db, "ringing in ears", "ENT")
    await record(db, "headaches", "Neurology")
    await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)

    result = await run("book_appointment", {"department": "Neurology"}, db)
    assert result["ok"] is False
    assert repository.list_appointments(db) == []


async def test_proposal_requires_a_recorded_symptom(db):
    result = await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    assert result["ok"] is False
    assert "record_symptom" in result["error"]


async def test_proposal_requires_a_patient_name(db):
    await record(db, "ringing in ears", "ENT")
    result = await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": ""}, db)
    assert result["ok"] is False


# --------------------------------- dates -----------------------------------

async def test_past_dates_are_refused(db):
    await record(db, "ringing in ears", "ENT")
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    result = await run("propose_booking", {"department": "ENT", "visit_date": yesterday, "patient_name": "John Doe"}, db)
    assert result["ok"] is False
    assert "past" in result["error"].lower()


async def test_unparseable_dates_are_refused(db):
    await record(db, "ringing in ears", "ENT")
    result = await run("propose_booking", {"department": "ENT", "visit_date": "next Tuesday", "patient_name": "John Doe"}, db)
    assert result["ok"] is False
    assert "YYYY-MM-DD" in result["error"]


async def test_absurdly_far_future_dates_are_refused(db):
    await record(db, "ringing in ears", "ENT")
    far = (date.today() + timedelta(days=900)).isoformat()
    result = await run("propose_booking", {"department": "ENT", "visit_date": far, "patient_name": "John Doe"}, db)
    assert result["ok"] is False


# ------------------------- the multi-department case -----------------------

async def test_two_departments_produce_two_appointments_with_separate_summaries(db):
    """The brief's own example: headaches AND hearing issues in one conversation."""
    await record(db, "recurring headaches", "Neurology", duration_days=30, severity="severe")
    await record(db, "ringing in both ears", "ENT", duration_days=3, severity="moderate")

    await run("propose_booking", {"department": "Neurology", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    neuro = await run("book_appointment", {"department": "Neurology"}, db)
    await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    ent = await run("book_appointment", {"department": "ENT"}, db)

    assert neuro["ok"] and ent["ok"]
    assert neuro["appointment_id"] != ent["appointment_id"]

    stored = {a.department: a.summary for a in repository.list_appointments(db)}
    assert set(stored) == {"Neurology", "ENT"}

    # The load-bearing assertion of the whole project.
    assert "headaches" in stored["Neurology"]
    assert "headaches" not in stored["ENT"], "ENT summary leaked neurological history"
    assert "ringing" in stored["ENT"]
    assert "ringing" not in stored["Neurology"], "Neurology summary leaked ENT history"


async def test_double_booking_the_same_slot_returns_the_same_appointment(db):
    await record(db, "ringing in ears", "ENT")
    await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    first = await run("book_appointment", {"department": "ENT"}, db)

    # A model that re-emits the call, or a user who says "yes" twice.
    await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    second = await run("book_appointment", {"department": "ENT"}, db)

    assert first["appointment_id"] == second["appointment_id"]
    assert second["already_existed"] is True
    assert len(repository.list_appointments(db)) == 1


async def test_pending_proposal_is_cleared_after_booking(db):
    await record(db, "ringing in ears", "ENT")
    await run("propose_booking", {"department": "ENT", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    await run("book_appointment", {"department": "ENT"}, db)

    memory = working.load(SESSION)
    assert memory.pending_booking is None
    assert memory.booked_departments == ["ENT"]

    # A second book without a fresh proposal must fail again.
    assert (await run("book_appointment", {"department": "ENT"}, db))["ok"] is False


async def test_retracted_symptom_leaves_the_summary(db):
    await record(db, "recurring headaches", "Neurology")
    await record(db, "dizziness", "Neurology")
    await run("retract_symptom", {"symptom": "headaches"}, db)

    await run("propose_booking", {"department": "Neurology", "visit_date": TOMORROW, "patient_name": "John Doe"}, db)
    await run("book_appointment", {"department": "Neurology"}, db)

    summary = repository.list_appointments(db)[0].summary
    assert "dizziness" in summary
    assert "headaches" not in summary
