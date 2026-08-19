# ADR 0001 — Tools stay in-process; MCP is not used

**Status:** Accepted · 2026-08-19

## Context

The agent exposes five tools to Gemini: `record_symptom`, `retract_symptom`,
`propose_booking`, `book_appointment`, `list_appointments`. Their schemas are
currently authored by hand as JSON dicts in `app/agent/tools.py` and dispatched
in-process by `validate_and_run`.

The Model Context Protocol (MCP) is the obvious alternative: define tools once on
an MCP server, let the model client discover them over JSON-RPC. The `google-genai`
SDK has experimental MCP support and will call MCP tools automatically.

The question this ADR answers: should tool definition and execution move behind MCP?

## Decision

**No. Tools remain in-process.** MCP is not adopted for the agent's own tool path.

## Rationale

### 1. MCP solves distribution; we do not have a distribution problem

MCP's value is N clients × M tool servers without N×M bespoke integrations. It pays
off when tools are owned by another team, reused by several clients, or deployed and
scaled independently.

Here the agent and its tools are one deployable, and the tools exist only to serve
this agent. Adding MCP inserts a transport hop between two Python modules that
currently import each other, and buys interoperability that nothing consumes.

### 2. A process boundary would cut through an open transaction

`_book_appointment(args, *, db, session_id, summariser)` performs four steps that
must succeed or fail together:

1. read Redis working memory to confirm a pending proposal exists (the consent gate)
2. read the symptom ledger **on `db`** — the request's already-open Postgres transaction
3. call the LLM to summarise that department's ledger slice
4. write the appointment **on the same transaction**, under an idempotency key

`db` is the caller's transaction handle. A tool running in another process cannot
join it. The options are both bad:

- **Separate connection on the tool server** — the write stops being atomic with the
  rest of the turn. A failure between step 2 and step 4 can leave an appointment
  referencing symptoms that rolled back.
- **Ship session state over the wire** — a hand-rolled distributed transaction over
  JSON-RPC, between modules that could simply import each other.

### 3. The trust boundary would invert

Today: **model proposes → application validates → application executes.** The gate
lives in the caller, which owns the conversation state it needs to check.

Under MCP the SDK executes tools automatically, so the gate must move into the tool
server — which has no access to this conversation's working memory. The client would
have to assert "the patient consented." A client asserting its own authorisation is
not an authorisation check.

Disabling automatic function calling to keep manual control is possible, but then MCP
provides only schema transport, at the cost of a process and a protocol.

### 4. MCP does not remove schema authoring

Two separate concerns get conflated:

| Concern | Who owns it |
|---|---|
| **Authoring** the contract — enum-constrained `department`, required ISO `visit_date` | Us, unavoidably. This *is* the security control that stops the model inventing a department. |
| **Transporting** the contract to the model | The only part MCP standardises |

Gemini consumes `FunctionDeclaration`s. MCP tool definitions are converted into
exactly that shape. The contract is authored either way; MCP adds a hop.

The real complaint — that hand-written JSON dicts are verbose and can drift from
their handlers — is about *authoring style*, and is addressed by deriving schemas
from typed Python signatures. That is a separate, orthogonal change.

## Consequences

**Accepted:**
- The tools are not reusable by any external client without additional work.
- Schema authoring stays our responsibility.

**Gained:**
- Booking remains atomic with the rest of the turn.
- The consent gate stays where the state it checks lives.
- One deployable, one process, no transport to debug.

## When to revisit

Adopt MCP if any of these become true:

- A second consumer appears (another agent, a Slack bot, an IDE client) — this is the
  case MCP is designed for and the calculus flips immediately.
- Tools move to a different team with an independent release cycle.
- Tools need to scale separately from the chat service.

The migration is contained: `validate_and_run` is the only dispatch point, so an MCP
server would wrap the same handlers. The hard part is not the protocol — it is moving
the consent gate and the transaction boundary, which is precisely why it is not free.

## Alternative considered: MCP as a second front door

Keep the in-process path exactly as-is and *additionally* expose the same handlers
over MCP for external clients. This preserves the gate and the transaction while
providing interoperability.

Rejected for now only because nothing consumes it yet, and an unused interface is a
maintenance cost. It is the correct shape if a second consumer appears.
