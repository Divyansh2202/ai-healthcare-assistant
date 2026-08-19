"""Memory behaviour: bounds, and what happens at the bound.

The interesting cases are all at the truncation boundary -- an uncapped history
is only a cost problem, but a badly-cut one is a correctness problem.
"""

from __future__ import annotations

import pytest

import app.config as cfg
from app.llm.base import Message, ToolCall
from app.memory import history, working
from app.memory.store import InProcessStore, reset_store_for_tests

SESSION = "sess_memory0001"


@pytest.fixture(autouse=True)
def _clean():
    reset_store_for_tests()
    original = cfg.settings.history_max_messages
    yield
    cfg.settings.history_max_messages = original


def exchange(i: int) -> list[Message]:
    """One realistic exchange: user, model tool call, tool result, model answer."""
    return [
        Message(role="user", content=f"turn {i}"),
        Message(role="model", tool_calls=[ToolCall(name="record_symptom", args={}, thought_signature=b"sig")]),
        Message(role="tool", tool_name="record_symptom", tool_response={"ok": True}),
        Message(role="model", content=f"answer {i}"),
    ]


def test_truncation_never_orphans_a_tool_response():
    """A naive messages[-N:] can start the window on a function response whose
    call was just dropped, and Gemini rejects that outright."""
    cfg.settings.history_max_messages = 10
    messages = [m for i in range(6) for m in exchange(i)]

    history.save(SESSION, messages)
    kept = history.load(SESSION)

    assert kept[0].role == "user"
    assert kept[0].tool_name is None


def test_every_tool_response_still_has_its_call():
    cfg.settings.history_max_messages = 9
    messages = [m for i in range(8) for m in exchange(i)]
    history.save(SESSION, messages)

    pending = 0
    for message in history.load(SESSION):
        if message.tool_calls:
            pending += len(message.tool_calls)
        elif message.role == "tool":
            assert pending > 0, "function response with no preceding call"
            pending -= 1


def test_history_stays_bounded():
    cfg.settings.history_max_messages = 12
    for i in range(30):
        history.append(SESSION, *exchange(i))
    assert len(history.load(SESSION)) <= 12


def test_thought_signatures_survive_trimming():
    cfg.settings.history_max_messages = 10
    messages = [m for i in range(6) for m in exchange(i)]
    history.save(SESSION, messages)

    for message in history.load(SESSION):
        for call in message.tool_calls:
            assert call.thought_signature == b"sig"


def test_working_memory_expires():
    store = InProcessStore()
    reset_store_for_tests(store)
    cfg.settings.working_memory_ttl_seconds = 0

    working.save(SESSION, working.WorkingMemory(patient_name="Rhea"))
    assert working.load(SESSION).patient_name is None   # already expired

    cfg.settings.working_memory_ttl_seconds = 1800


def test_corrupt_history_does_not_break_the_turn():
    """Redis holding junk must start a fresh conversation, not 500."""
    from app.memory.store import get_store

    get_store().set_with_ttl("hist:" + SESSION, "{not json", 60)
    assert history.load(SESSION) == []


def test_a_redis_outage_mid_conversation_degrades_instead_of_500ing():
    """Connecting at startup is not the only way Redis fails. A read that
    raises would take down the turn; the patient repeats themselves instead."""
    from app.memory.store import RedisStore

    class BrokenClient:
        def get(self, *a, **k): raise ConnectionError("redis down")
        def set(self, *a, **k): raise ConnectionError("redis down")
        def delete(self, *a, **k): raise ConnectionError("redis down")

    reset_store_for_tests(RedisStore(BrokenClient()))

    assert working.load(SESSION) == working.WorkingMemory()   # empty, not an exception
    assert history.load(SESSION) == []
    working.save(SESSION, working.WorkingMemory(patient_name="Rhea"))   # must not raise
    history.append(SESSION, Message(role="user", content="hi"))
