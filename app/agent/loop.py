"""The agent loop.

Shape: load state -> call model -> if it proposed tools, validate and run them,
feed results back, repeat -> stop on a text answer or a hard ceiling.

Three decisions worth reading before changing this:

1. STEP CEILING AND TOOL CEILING ARE SEPARATE. A step is one model call. A
   ceiling on steps alone still allows one step to emit twenty tool calls, so
   both are bounded.

2. ASSISTANT TEXT STREAMS AT SENTENCE GRANULARITY. Token-by-token streaming
   would put a drug recommendation on the patient's screen before the
   medical-advice guard ever ran. Buffering the whole turn instead would make
   the UI feel dead for seconds. So text is released one complete sentence at
   a time, each one checked before it leaves: the patient sees output arriving
   continuously, and nothing reaches them unchecked. A violation stops the
   stream and replaces the remainder with a refusal.

3. TOOL DISPATCH IS AWAITED. Booking calls the summariser, which is an LLM
   call, so the whole tool path is async rather than bridged across a worker
   thread and a nested event loop.

4. GUARDRAILS RUN ON BOTH SIDES. Input is sanitised and scanned before it
   reaches the model; output is checked before it reaches the patient.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from app.agent import prompts, tools
from app.agent.schemas import Department, DoctorSummary
from app.config import LLMConfig, settings
from app.db import repository
from app.guardrails import injection, medical, pii
from app.llm.base import LLMProvider, Message, ToolCall, Usage
from app.llm.usage import estimate_cost_usd
from app.memory import history as history_store
from app.memory import working

logger = logging.getLogger(__name__)

# A sentence ends at . ! or ? followed by whitespace, or at a newline. Kept
# deliberately simple: the cost of an occasional early split is a slightly odd
# stream boundary, not a safety failure.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")

REFUSAL_INJECTION = (
    "I can only help with booking appointments and noting symptoms, so I can't act on "
    "that. Tell me what's bothering you and I'll get you to the right department."
)


@dataclass
class AgentEvent:
    """One thing that happened, streamed to the client as SSE."""

    type: str                       # text | tool | status | done | error
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnMetrics:
    usage: Usage = field(default_factory=Usage)
    ttft_ms: float | None = None
    latency_ms: float = 0.0
    steps: int = 0
    tool_calls: int = 0
    model: str = ""
    guardrails_triggered: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cached_tokens": self.usage.cached_tokens,
            "thoughts_tokens": self.usage.thoughts_tokens,
            "total_tokens": self.usage.total_tokens,
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
            "latency_ms": round(self.latency_ms, 2),
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "model": self.model,
            "estimated_cost_usd": estimate_cost_usd(self.usage, self.model),
            "guardrails_triggered": self.guardrails_triggered,
        }


class HealthcareAgent:
    """One instance per request.

    `_summary_usage` accumulates the tokens spent by summariser calls during a
    single turn, so it must not be shared across concurrent turns. The /chat
    handler constructs a fresh agent per request, which keeps that true.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        self._summary_usage: Usage = Usage()

    # ------------------------------ summariser -----------------------------

    async def summarise_department(
        self, department: Department, entries, config: LLMConfig
    ) -> str:
        """Build the doctor-facing summary from ONE department's ledger.

        Structured output, and deliberately no tools attached to this call --
        older Gemini models reject tools+response_schema together, and the
        model is runtime-configurable.
        """
        lines = []
        for entry in entries:
            bits = [entry.symptom]
            if entry.duration_days is not None:
                bits.append(f"{entry.duration_days} days")
            if entry.severity and entry.severity != "unknown":
                bits.append(f"severity {entry.severity}")
            if entry.notes:
                bits.append(entry.notes)
            lines.append(", ".join(bits))

        try:
            result = await self.provider.generate_structured(
                system_prompt=prompts.SUMMARY_SYSTEM_PROMPT,
                user_content=prompts.summary_user_content(department.value, lines),
                schema=DoctorSummary.response_schema(),
                config=config,
            )
            summary = DoctorSummary.model_validate(result.data)
            self._summary_usage = self._summary_usage + result.usage
            return summary.to_summary_text()
        except Exception as exc:
            # A summary failure must not lose the appointment. Fall back to the
            # ledger itself, which is factual by construction.
            logger.warning(
                "structured summary failed for %s (%s: %s); using ledger fallback",
                department.value, exc.__class__.__name__, exc,
            )
            return f"Patient reports: {'; '.join(lines)}."

    # -------------------------------- turn ---------------------------------

    async def run_turn(
        self,
        *,
        db: Session,
        session_id: str,
        user_message: str,
        config: LLMConfig,
    ) -> AsyncIterator[AgentEvent]:
        started = time.perf_counter()
        metrics = TurnMetrics(model=config.model)
        self._summary_usage = Usage()

        # --- input guardrails -------------------------------------------
        scan = injection.scan(user_message)
        if scan.signals:
            metrics.guardrails_triggered.append(f"injection:{','.join(scan.signals)}")
            logger.warning("injection signals %s in session %s", scan.signals, session_id)

        if scan.should_refuse:
            metrics.latency_ms = (time.perf_counter() - started) * 1000
            yield AgentEvent("text", {"delta": REFUSAL_INJECTION})
            yield AgentEvent("done", {"metrics": metrics.as_dict(), "refused": True})
            return

        redaction = pii.redact(scan.sanitized)
        if redaction.had_pii:
            metrics.guardrails_triggered.append(f"pii:{','.join(sorted(set(redaction.found)))}")

        clean_message = redaction.text

        # --- state -------------------------------------------------------
        memory = working.load(session_id)
        memory.turn_count += 1
        working.save(session_id, memory)

        recorded: dict[str, list[str]] = {}
        for department_name in repository.departments_in_session(db, session_id):
            department = next((d for d in Department if d.value == department_name), None)
            if department is not None:
                recorded[department_name] = [
                    r.symptom for r in repository.ledger_for_department(db, session_id, department)
                ]

        context = prompts.session_context(
            memory.patient_name, recorded, memory.booked_departments, memory.pending_booking
        )

        messages = history_store.load(session_id)
        messages.append(
            Message(role="user", content=f"{context}\n\n{injection.wrap_untrusted(clean_message)}")
        )
        new_messages: list[Message] = [Message(role="user", content=clean_message)]

        declarations = tools.tool_declarations()
        system = prompts.system_prompt(date.today())
        assistant_text = ""

        # --- agent loop --------------------------------------------------
        for step in range(settings.max_agent_steps):
            metrics.steps = step + 1
            step_text: list[str] = []
            step_calls: list[ToolCall] = []
            pending = ""
            blocked = False

            yield AgentEvent("status", {"state": "thinking"})
            first_token_seen = False

            async for event in self.provider.stream_turn(
                system_prompt=system, messages=messages, tools=declarations, config=config
            ):
                if event.text:
                    if not first_token_seen:
                        first_token_seen = True
                        yield AgentEvent("status", {"state": "responding"})
                    if blocked:
                        continue
                    pending += event.text
                    # Release only whole sentences, each one guard-checked.
                    while True:
                        match = _SENTENCE_END.search(pending)
                        if match is None:
                            break
                        sentence, pending = pending[: match.end()], pending[match.end() :]
                        verdict = medical.check_output(sentence)
                        if not verdict.allowed:
                            metrics.guardrails_triggered.append(f"medical:{verdict.violation}")
                            logger.warning(
                                "blocked %s mid-stream in session %s: %r",
                                verdict.violation, session_id, verdict.matched,
                            )
                            step_text.append(verdict.safe_text)
                            yield AgentEvent("text", {"delta": verdict.safe_text, "replace": True})
                            blocked, pending = True, ""
                            break
                        step_text.append(sentence)
                        yield AgentEvent("text", {"delta": sentence})
                elif event.tool_call is not None:
                    step_calls.append(event.tool_call)
                    yield AgentEvent("tool", {"name": event.tool_call.name})

            # Flush whatever did not end in a sentence boundary.
            if pending and not blocked:
                verdict = medical.check_output(pending)
                if not verdict.allowed:
                    metrics.guardrails_triggered.append(f"medical:{verdict.violation}")
                    logger.warning(
                        "blocked %s at flush in session %s: %r",
                        verdict.violation, session_id, verdict.matched,
                    )
                    step_text.append(verdict.safe_text)
                    yield AgentEvent("text", {"delta": verdict.safe_text, "replace": True})
                else:
                    step_text.append(pending)
                    yield AgentEvent("text", {"delta": pending})

            turn = self.provider.last_turn()
            metrics.usage = metrics.usage + turn.usage
            if metrics.ttft_ms is None and turn.ttft_ms is not None:
                metrics.ttft_ms = turn.ttft_ms

            assistant_text = "".join(step_text).strip()

            model_message = Message(role="model", content=assistant_text, tool_calls=step_calls)
            messages.append(model_message)
            new_messages.append(model_message)

            if not step_calls:
                break

            if len(step_calls) > settings.max_tool_calls_per_turn:
                step_calls = step_calls[: settings.max_tool_calls_per_turn]
                metrics.guardrails_triggered.append("tool_call_ceiling")

            for call in step_calls:
                metrics.tool_calls += 1
                result = await tools.validate_and_run(
                    call.name,
                    call.args,
                    db=db,
                    session_id=session_id,
                    turn=memory.turn_count,
                    summariser=lambda d, e: self.summarise_department(d, e, config),
                )
                tool_message = Message(
                    role="tool", tool_name=call.name, tool_response=result
                )
                messages.append(tool_message)
                new_messages.append(tool_message)
                yield AgentEvent("tool", {"name": call.name, "ok": result.get("ok", False)})
        else:
            metrics.guardrails_triggered.append("max_steps_exceeded")
            yield AgentEvent(
                "text",
                {"delta": "Sorry, I got stuck on that. Could you tell me again what's bothering you?"},
            )

        # --- persist ------------------------------------------------------
        history_store.append(session_id, *new_messages)

        if memory.last_question_asked is None or assistant_text:
            working.update(session_id, last_question_asked=assistant_text[:300] or None)

        metrics.usage = metrics.usage + self._summary_usage
        metrics.latency_ms = (time.perf_counter() - started) * 1000
        yield AgentEvent("done", {"metrics": metrics.as_dict()})
