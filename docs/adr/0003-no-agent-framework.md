# ADR 0003 — No agent framework (LangChain / LangGraph)

**Status:** Accepted · 2026-08-19

## Context

The agent loop, tool dispatch, retry, and state handling are written directly
against the `google-genai` SDK in `app/agent/loop.py` (~180 lines). The obvious
alternative is an orchestration framework — LangGraph for a stateful graph,
LangChain for the broader integration surface, or CrewAI / AutoGen for
multi-agent shapes.

This is not a "frameworks are bad" decision. LangGraph in particular is a good
fit for the *shape* of a clinical workflow: explicit directed graph, conditional
edges, durable checkpointing, and native human-in-the-loop via interrupts. Those
are real strengths and they map onto healthcare intake honestly.

## Decision

**No framework.** The loop is written directly.

## Rationale

### 1. The framework would hide the thing being assessed

This project is evaluated on *"Tool Calling & Agent Design"*. A framework moves
the loop, the tool boundary and the stopping condition into someone else's
abstraction. What remains to read is configuration. The decisions worth showing
— that the model proposes and the application executes, that booking needs a
recorded proposal, that step and tool-call budgets are separate counters — would
be invisible or expressed as framework options.

### 2. Our control requirements are ~30 lines, not a subsystem

The non-negotiables are:

| Requirement | Implementation |
|---|---|
| Model proposes, app executes | one dispatch function, `validate_and_run` |
| Consent before an irreversible write | check working memory for a matching proposal |
| Bounded work | `for step in range(MAX_AGENT_STEPS)` plus a tool-call cap |
| Tools share the request transaction | pass `db` into the handler |

None of these needs a graph engine. LangGraph's value compounds with graph
*complexity* — branching, parallel nodes, durable resume across process
restarts, approval queues. This agent is a linear loop with a ceiling.

### 3. A framework brings its own failure modes, and we already have enough

The bugs that actually cost time on this project were all at the provider
boundary, and every one of them would have been *harder* to find through a
framework abstraction:

- Gemini 3 rejects a replayed function call without its `thought_signature`
- `await generate_content_stream(...)` does not issue the request; the SDK defers
  it to first iteration, so model fallback silently never triggered
- `gemini-3.6-flash` rejects `thinking_budget=0` that `gemini-3.5-flash` accepts
- the OpenInference tracer substitutes a stream wrapper implementing `__aiter__`
  but not `__anext__`

Each was diagnosed by reading our own ~40 lines of streaming code. Behind a
framework's provider adapter, the same investigation means reading someone
else's adapter and hoping the fix is exposed as configuration.

### 4. Dependency weight is a deployment cost

The whole application runs on FastAPI, SQLAlchemy, Redis, `google-genai` and
pydantic. LangChain's integration surface is broad and its transitive dependency
tree is large, which matters for a deliverable that has to build and start on a
reviewer's machine from `docker compose up`.

## Precedent

A production agent in this domain (46 tools, four model providers, real users)
uses the Vercel AI SDK's tool primitive and its own orchestration rather than
LangChain or LangGraph. At 46 tools and four providers — well past the point
where framework value is usually argued — it still owns the loop.

## Consequences

**Accepted:**
- We own the retry, fallback and streaming code, including its bugs.
- No free checkpointing, no built-in graph visualisation, no ecosystem of
  pre-built nodes.
- Adding genuinely parallel or branching flows later means writing that
  ourselves or migrating.

**Gained:**
- The agent loop is ~180 readable lines with the control flow explicit.
- Provider-boundary bugs are debuggable in our own code.
- One less abstraction between a model proposal and a database write.

## When to revisit

Adopt LangGraph when any of these is true:

- **Durable resume is required** — a conversation must survive a process restart
  mid-turn and continue from the exact node. Today a crash mid-turn loses the
  turn (the symptom ledger survives; the in-flight step does not).
- **Human-in-the-loop becomes asynchronous** — a clinician approves a booking
  hours later, so the graph must suspend and resume rather than hold a request.
- **The flow genuinely branches or parallelises** — several departments assessed
  concurrently, or a triage sub-agent running alongside intake.
- **The team grows past the point where a shared vocabulary beats bespoke code.**

The migration path is contained: `next_action` and the step loop are the graph;
`validate_and_run` is the tool node. The consent gate and the transaction
boundary are the parts that would need care, for the same reason they are the
hard part of the MCP migration in ADR 0001.
