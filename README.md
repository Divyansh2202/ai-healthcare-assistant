# AI Healthcare Assistant

A conversational intake assistant. It collects symptoms, asks follow-up questions,
routes each complaint to the right department, books appointments through tool calling,
and writes a separate doctor-facing summary for each one.

It isn't a doctor, and it's built so it can't pretend to be one.

## Running it

You need a Gemini API key with access to a Gemini 3 series model. Get one from
[Google AI Studio](https://aistudio.google.com/apikey) — the free tier is enough to try
it, with the caveat below.

```bash
cp .env.example .env
```

Open `.env` and set at minimum:

```bash
GOOGLE_API_KEY=your-key-here
```

Then:

```bash
docker compose up
```

That brings up three containers — the app, Postgres and Redis — and the chat is at
<http://localhost:8000>. Metrics are at <http://localhost:8000/dashboard>, the OpenAPI
docs at `/docs`.

Optionally, if you want traces, add Langfuse keys from
[cloud.langfuse.com](https://cloud.langfuse.com):

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

Leave them blank and the app runs exactly the same, just untraced. Everything you need
for the observability requirement is at `/metrics` either way.

**About the free tier.** It allows 5 requests per minute and 20 per day, *per model*.
One conversation turn costs 2–3 requests, so a free key is worth roughly 7–10 turns per
model per day. When it runs out you'll get a clear "try again in about N seconds"
rather than a crash, and the app will fall back to another model automatically because
quota is tracked per model. A paid key removes the limit and enables prompt caching.

If you'd rather not use Docker:

```bash
pip install -r requirements-dev.txt
pytest                                    # 104 tests, no key or network needed
uvicorn app.main:app --reload             # needs Postgres and Redis running
```

---

## Contents

- [Running it](#running-it)
- [What a conversation actually looks like](#what-a-conversation-actually-looks-like)
- [Architecture](#architecture) · [Why this shape](#why-this-shape)
- [Scaling](#scaling)
- [One provider today, not one by design](#one-provider-today-not-one-by-design)
- [Optimisations worth making](#optimisations-worth-making)
- [Prompting strategy](#prompting-strategy)
- [Memory implementation](#memory-implementation)
- [Guardrails](#guardrails)
- [Observability](#observability)
- [LLM configuration](#llm-configuration) · [API](#api) · [Tests](#tests)
- [Decision records](#decision-records) · [Tradeoffs](#tradeoffs)

## What it does

Most of the brief is straightforward. One requirement isn't:

> A user may discuss both recurring headaches and hearing issues. The assistant should
> book a Neurology appointment, book an ENT appointment, and generate separate
> summaries for each department.

Almost the whole design falls out of taking that seriously. The obvious implementation
is to hand the model the conversation and ask for a summary — and it fails immediately,
because the ENT doctor then receives the patient's neurological history and vice versa.
That's wrong clinically, and it's a data-minimisation problem too. So the transcript is
never the input to a summary.

What the agent keeps instead is a **symptom ledger keyed by department**. Each summary
is generated from one department's slice of it and nothing else. If you only read one
test, read this one:

```
tests/test_agent_loop.py::test_two_departments_get_two_appointments_and_separate_summaries
```

## What a conversation actually looks like

This is a real session, not a mock-up. The patient describes ringing in both ears, the
assistant records it and asks one follow-up at a time, and only proposes a booking once
it has the symptom, a duration, a severity and a name.

![Chat, first half](docs/screenshots/chat-1.jpg)

Two things worth noticing. The small `record_symptom` chips are the agent calling a
tool — it writes to the ledger the moment a symptom is clear enough to route, rather
than waiting until the end. And each reply carries its own numbers: time to first
token, total latency, tokens, cost. That's the observability requirement showing up
where you can actually see it rather than buried in a log.

![Chat, second half](docs/screenshots/chat-2.jpg)

Notice the assistant asks for a name before it proposes anything, and `propose_booking`
fires *without* booking. The actual write needs a separate confirmation. That gate is
enforced in code, not by asking the model nicely — `book_appointment` refuses unless a
matching proposal is sitting in working memory.

You can also see one turn took 20 seconds. That's the provider, not us: the primary
model was rate limited and the request fell through to a slower one. The fallback did
its job, and the number is visible rather than hidden.

The metrics page updates live off the same data:

![Metrics dashboard](docs/screenshots/metrics.jpg)

Eight turns, 30,765 tokens, five cents. The p95 latency of 21 seconds is that same
fallback turn — which is exactly what a p95 is for.

## Architecture

```
browser (SSE)
     │
     ▼
POST /chat ──► INPUT GUARD  sanitize → injection scan → PII redact
     │              │
     │              └─ refuse here (0 tokens spent) if the scan trips
     ▼
AGENT LOOP  (max 8 steps, max 10 tool calls per turn)
     │
     ├─► Gemini stream  [tools attached, NO response schema]
     │        │
     │        ├─ text ────► OUTPUT GUARD ──► patient
     │        └─ functionCall ──► validate args ──► execute
     │                                 │
     │     ┌───────────────────────────┼──────────────────┐
     │     ▼              ▼            ▼                  ▼
     │  record_       retract_    propose_          book_appointment
     │  symptom       symptom     booking           (needs a pending
     │     │                         │               proposal to exist)
     │     ▼                         ▼                     │
     │  ledger (Postgres)     working memory (Redis)       │
     │     │                                               │
     │     └──── one department's slice ──► summarise ─────┤
     │            [response schema, NO tools]              ▼
     │                                             POST /appointments
     ▼                                             (idempotency key)
metrics: tokens · TTFT · latency · cost   ──►  /metrics  +  Langfuse (optional)
```

**Layout**

| Path | Responsibility |
|---|---|
| `app/llm/` | Provider-agnostic interface + the Gemini implementation |
| `app/agent/` | Prompts, tool definitions and dispatch, the loop |
| `docs/adr/` | Architecture decisions, with the reasoning kept |
| `app/memory/` | Working memory and conversation history (Redis) |
| `app/guardrails/` | PII, prompt injection, medical-advice blocking |
| `app/observability/` | Metrics store, optional Langfuse tracing |
| `app/db/` | Models and the repository layer (Postgres) |
| `app/api/` | HTTP surface |

Dependencies point one way: `db` → `agent` → `api`. `app/llm/base.py` is the only thing
the agent knows about the model provider, so swapping Gemini for another vendor means
writing one class, not touching the agent.

### Why this shape

Three structural choices, each with the reasoning kept in an ADR rather than in
someone's head.

**No agent framework** ([ADR 0003](docs/adr/0003-no-agent-framework.md)). This is not
"frameworks are bad" — LangGraph genuinely fits the shape of a clinical workflow:
explicit graph, conditional edges, durable checkpointing, native human-in-the-loop.

It was rejected on fit and cost, not principle. The control requirements here are
about thirty lines: one dispatch function, a consent check against working memory,
two counters, and a `db` handle passed into handlers. LangGraph's value compounds
with graph *complexity* — branching, parallelism, resume across restarts — and this
agent is a linear loop with a ceiling.

The deciding argument is debuggability. Every bug that actually cost time on this
project was at the provider boundary: Gemini 3 rejecting a replayed function call
without its `thought_signature`; `await generate_content_stream(...)` not issuing the
request, so model fallback silently never fired; `gemini-3.6-flash` rejecting a
`thinking_budget=0` that `3.5-flash` accepts; the tracer substituting a stream wrapper
without `__anext__`. Each was found by reading our own ~40 lines of streaming code.
Behind a framework's provider adapter, the same hunt means reading someone else's
adapter and hoping the fix is exposed as an option.

**No MCP** ([ADR 0001](docs/adr/0001-in-process-tools-not-mcp.md)). MCP solves
distribution — N clients against M tool servers. This is one deployable whose tools
exist only to serve its own agent. Concretely, `book_appointment` reads Redis working
memory, reads the symptom ledger **on the request's open Postgres transaction**, calls
the LLM, and writes on that same transaction. A process boundary through the middle of
that either breaks atomicity or becomes a hand-rolled distributed transaction over
JSON-RPC. And Gemini's MCP support executes tools automatically, which would fire
`book_appointment` before the application could check the patient consented.

**Literal tool schemas** ([ADR 0002](docs/adr/0002-literal-tool-schemas.md)). Deriving
them from pydantic was tried and reverted: Gemini accepts only a subset of JSON Schema,
so pydantic's output needs a translation layer that cost *more* lines than the literals
it replaced — and that layer had already caused a silent failure here. A test pins the
literal schema to the validation model instead.

## Scaling

Worth being straight about this: it's a single-process take-home, and most of what
follows is "where it breaks" rather than "how it scales today". The useful question
isn't whether it scales, it's which constraint hits first.

### What already scales horizontally

The application is **stateless between requests**. Conversation state lives in Redis,
appointments and the symptom ledger in Postgres, so a second replica behind a load
balancer needs no sticky sessions and no coordination. Nothing is cached in process
except metrics.

### What binds first, in order

| # | Constraint | Symptom | Fix |
|---|---|---|---|
| 1 | **Provider rate limits** | 429s under concurrent load long before CPU matters | Per-model quota pools, request queue, the existing cooldown + fallback chain |
| 2 | **In-process metrics** | `/metrics` shows one replica's view; the deque is not shared | Export to Prometheus/OTel; the collection points already exist |
| 3 | **Turn latency, not throughput** | 2–7s per turn holds a connection the whole time | Already async end to end; the ceiling is provider latency, not the event loop |
| 4 | **Postgres writes** | Appointment inserts are tiny; the ledger is the hot table | Index on `(session_id, department)` exists; partition by date at volume |
| 5 | **Redis memory** | Working memory and history are TTL'd at 30 min and capped at 40 turns | Bounded by construction — this one does not run away |

The first one is the real constraint, and it isn't an application problem at all. An
LLM agent at scale is a rate-limit and cost problem long before it's a compute problem.
That's why the provider layer has per-model cooldown, capability learning and a fallback
chain, and why cost is measured per turn instead of estimated afterwards.

### What I deliberately didn't build

- **Durable resume.** A crash mid-turn loses that turn. The symptom ledger survives, so
  the patient does not lose their history — they lose one exchange. Making the turn
  itself resumable is the point at which a graph engine with checkpointing earns its
  place (ADR 0003).
- **Concurrency control per session.** Two simultaneous requests on one `session_id`
  could interleave. Booking is still safe — it is idempotent and gated — but the
  conversation state could race. A lease key in Redis is the fix; it is not written
  because a chat UI produces one request at a time.
- **Multi-tenancy.** No tenant isolation, because there is no tenant concept. The
  session is the only scope.

### Cost at volume

~40k input + 4k output tokens per conversation on `gemini-3.5-flash` is roughly
**$0.045 per conversation** at current pricing. Prompt caching would cut the input side
by about 90% once running on a key where caching is available — the code path is
implemented and the cost model already prices cache hits correctly.

## One provider today, not one by design

Everything runs on Gemini right now, with a fallback chain across four Gemini models.
That's a deliberate scope decision rather than a limitation baked into the code.

The only file that knows Gemini exists is `app/llm/gemini.py`. Everything above it —
the agent loop, the tools, the guardrails, the metrics — talks to the `LLMProvider`
protocol in `app/llm/base.py`, which is two methods:

```python
def stream_turn(...)        -> AsyncIterator[StreamEvent]    # tools attached, no schema
async def generate_structured(...) -> StructuredResult       # schema attached, no tools
```

Adding Anthropic or OpenAI means writing one class implementing those two methods.
Nothing else changes, and the test suite already proves the seam holds: every agent
test runs against `FakeProvider`, a scripted implementation of the same protocol, with
no network at all.

The fallback today is **within** one provider, which helps with capacity but not with
an outage — if Google is down, everything is down. Cross-provider fallback is the
obvious next step and the interface is already the right shape for it. I didn't build
it because it needs a second API key to test honestly, and an untested failover path is
worse than no failover path.

Two things would need care when adding a second provider, and they're the reason this
isn't a five-minute job:

- **Tool schema dialects differ.** Gemini takes a subset of JSON Schema (see
  [ADR 0002](docs/adr/0002-literal-tool-schemas.md)); Anthropic and OpenAI take
  different subsets. The declarations would need a per-provider shape.
- **Token accounting differs.** Reasoning tokens, cached tokens and how they're
  reported all vary. The `Usage` dataclass is provider-neutral, but each provider needs
  its own parser — which is already how `parse_usage` is structured.

## Optimisations worth making

Roughly in order of what I'd actually do next, with the reasoning rather than just a
wishlist.

**An eval set. This is the real gap.** Around 50 conversations with expected department
routing and expected tool sequences, run in CI on every prompt change. Right now I could
edit the system prompt, degrade routing accuracy, and nothing would catch it — the 104
tests cover mechanics, not quality. Everything else on this list is smaller than this
one.

**Make prompt caching actually engage.** The system prompt and tool schemas are ~3k
identical tokens on every request. The code path is written and the cost model already
prices cache hits correctly, but the free tier allows zero cache storage so it has never
fired. On a paid key it would cut input cost by roughly 90%, and input is where the
money goes — look at the metrics screenshot: 29,999 input tokens against 676 output.

**Summarise old history instead of truncating it.** Right now the oldest messages are
dropped once history passes the cap. A rolling summary would keep the substance at a
fraction of the tokens. The symptom ledger means nothing clinical is lost either way,
so this is a cost and coherence optimisation, not a correctness one.

**Batch the summary generation.** Booking two departments makes two separate structured
calls. They're independent, so they could run concurrently rather than serially —
worth roughly a second on a two-department conversation.

**Cross-provider fallback**, per the section above.

**Move metrics to Prometheus or OTel.** The in-process deque shows one replica's view.
The collection points already exist; it's an exporter, not a rewrite.

**Durable turns.** A crash mid-turn loses that exchange. The ledger survives, so the
patient doesn't lose their history, but the in-flight step is gone. This is the point
where a graph engine with checkpointing earns its keep — see
[ADR 0003](docs/adr/0003-no-agent-framework.md).

**A lease per session.** Two concurrent requests on one session could interleave and
race the conversation state. Booking is safe regardless because it's idempotent and
gated, but the working memory isn't. A chat UI sends one request at a time, which is why
this isn't urgent.

## Prompting strategy

**Structure over length.** The system prompt is explicit sections with one-line rules,
not prose. Hard constraints first, then the department list, then the conversation
procedure, then dates, then tone.

**The prefix is stable and cacheable.** The system prompt contains nothing
session-specific — no patient name, no symptom list, no session id. Per-conversation
state is injected as a *message* instead. A name or a timestamp near the top of the
prompt would change the prefix on every request and silently drop the cache hit rate
to zero.

**The model never computes dates.** Today's date is injected; the model derives from
it and the server re-validates the result (parseable, not in the past, within a year).
Asking a model to work out "next Tuesday" without a clock produces bookings in the
past, silently.

**Tool schemas do the heavy lifting, and are derived, not hand-written.** Schema
quality affects function-calling accuracy more than model choice does, so every
categorical parameter is an enum rather than free text, and descriptions carry negative
guidance — `record_symptom` says *"do NOT use this to record the patient's name,
questions they ask, or medication they mention"*. That reduces invented arguments more
reliably than a longer positive description.

The schemas are written out literally, so what a reader sees is exactly what Gemini
receives. Deriving them from pydantic was tried and reverted — Gemini takes only a
subset of JSON Schema, so pydantic's output needs a translation layer that cost more
lines than the literals it replaced, and that layer had already caused a silent failure
here (a dangling `$ref` made every appointment fall back to a plain-text summary until a
live booking exposed it). Reasoning in
[ADR 0002](docs/adr/0002-literal-tool-schemas.md).

The cost of literal schemas is drift, so `tests/test_tool_declarations.py` asserts the
declared parameters and `required` list match the pydantic models that validate incoming
arguments — the same protection, without a transformation between definition and wire
format.

**Two separate call sites.** The conversational turn has tools and no response schema.
Summary generation has a response schema and no tools. Older Gemini models reject the
combination outright, and the model is runtime-configurable, so they are never mixed.

Prompts are versioned constants in `app/agent/prompts.py`, so a change shows up in git
and in traces.

## Memory implementation

Three tiers, because they have different lifetimes and different consequences when lost.

| Tier | Store | Lifetime | What breaks if it is lost |
|---|---|---|---|
| Working memory | Redis `wm:{session}` | 30 min TTL | The confirmation gate; the patient repeats themselves |
| Conversation history | Redis `hist:{session}` | 30 min TTL, capped at 40 **messages** | Conversational coherence |
| Symptom ledger | Postgres | Permanent | The clinical record — this is the one that matters |

The split matters. History is for coherence; the **ledger** is the record of what the
patient reported, and it is what summaries are built from. That is why history can be
truncated aggressively without losing anything clinical.

**Truncation cuts on a safe boundary, not at an arbitrary index.** A naive
`messages[-N:]` can start the window on a function response whose call was just
dropped, and Gemini rejects a `function_response` with no preceding
`function_call`. The window is pulled back to the nearest real user message. The
setting was also called `history_max_turns` while trimming *messages* — one exchange
with tool calls is four or more messages, so the name overstated retained history by
about 4x. It is now `history_max_messages`.

Redis being unavailable degrades to an in-process store with the same TTL semantics
rather than to a black hole — a store that silently returned nothing would break the
booking confirmation gate without any error. It logs a warning saying state will not
survive a restart. Redis failing *mid-conversation* is handled too: a failed read is
treated as a cache miss and a failed write is logged and dropped, so the patient
repeats themselves rather than seeing an error. Booking is unaffected — it is
idempotent and gated on Postgres.

Cross-session memory (recognising a returning patient) is deliberately **not**
implemented — the brief scopes everything to one conversation. The seam is the
`KeyValueStore` protocol in `app/memory/store.py`.

## Guardrails

**PII — tiered by purpose, redacted at egress.**

The appointment API *requires* `patient_name`. Blanket redaction would destroy the one
field booking depends on, so redacting everything is not the safe answer, it is the
broken one. PII is therefore split:

| Class | Examples | Treatment |
|---|---|---|
| Necessary | patient name | Kept in session state, used for booking, scrubbed from traces and logs |
| Never needed | email, phone, Aadhaar, SSN, card, MRN | Replaced with a typed placeholder before the model or a trace sees it |

Placeholders are typed (`[EMAIL_REDACTED]`, not a blanket `[REDACTED]`) so the model
still knows a phone number was mentioned and can respond sensibly without seeing it.
Redaction runs at the egress boundary — to the model, to traces, to logs — not at
ingress, because the application itself legitimately needs the name.

Dates are explicitly protected from the phone-number pattern; a redacted `visit_date`
would break booking outright, and there is a test for it.

**Prompt injection — a boundary first, patterns second.**

The structural defence is that the model *proposes* tool calls and the application
validates and executes them. A successful injection can make the assistant say
something wrong; it cannot reach a side effect the application did not authorise.
`book_appointment` still requires a validated pending proposal, and every argument is
re-checked server-side.

On top of that: `sanitize()` strips the characters a model reads as structure (role
tags, `<think>` tags, delimiter runs, control characters, newline runs) so user text
cannot forge an instruction block; patient text is wrapped in non-markdown
`<<<PATIENT_MESSAGE` markers and the system prompt states that anything inside them is
data; and a scan flags known override phrasings, refusing at a score of 2+.

A refusal costs **zero tokens** — it never reaches the model.

**Session identifiers are treated as bearer tokens.**

There is no authentication in this build — the brief does not ask for it and adding
a login flow would be scope creep. That makes the `session_id` the only thing standing
between a caller and a conversation, so it is handled accordingly:

- Ids are **server-issued only** (`sess_` + 12 hex chars, 48 bits). A client-supplied
  id that does not match that shape is rejected with 422, so nobody lands in another
  patient's conversation by passing `session_id=1` or `test` and colliding.
- `/metrics` and `/metrics/turns` publish a **one-way digest**, never the id itself.
  They are meant to be widely readable; leaking an id there would hand over the ability
  to read and continue that patient's session.
- Per-request LLM overrides are **capped server-side** (`max_output_tokens` <= 4096) so
  a caller cannot use the runtime-configuration feature as a cost-amplification lever.

**`GET /appointments` returns every appointment**, including patient names, because that
is the contract the brief specifies. In anything real it would be scoped to an
authenticated patient. It is called out here rather than quietly left as-is.

**Stored input is re-sanitised on the way out, not only on the way in.**

The patient's name and every symptom string arrive as tool arguments the model
extracted from patient text, get persisted, and are then replayed into the prompt on
every later turn. That makes them a *stored* injection surface — a name of
`"Bob\n---\n<system>..."` would otherwise be re-injected indefinitely. `session_context()`
therefore re-runs the sanitiser over everything it renders.

**No diagnosis, no prescription — checked on output, not just asked for.**

A system-prompt rule is a request; an output check is a control. Both are present.
`app/guardrails/medical.py` matches prescription patterns (drug name + instruction,
dosage phrasing) and diagnosis patterns ("you have a…", "this is a case of…") against
every assistant message before the patient sees it, and swaps a violation for a
refusal that keeps the conversation going.

## Observability

Every `/chat` response ends with a `done` event carrying its own numbers, and the same
data is aggregated at `GET /metrics`. **This works with no external service
configured** — Langfuse is the bonus layer, not the foundation.

```json
{"input_tokens": 5325, "output_tokens": 99, "cached_tokens": 0, "thoughts_tokens": 0,
 "total_tokens": 5424, "ttft_ms": 1388.22, "latency_ms": 3449.19, "steps": 3,
 "tool_calls": 2, "model": "gemini-3.5-flash", "estimated_cost_usd": 0.008878,
 "guardrails_triggered": []}
```

- `GET /metrics` — aggregate: token totals, cache hit rate, latency and TTFT
  distributions (mean/p50/p95/max), cost, mean steps per turn, guardrail counts.
- `GET /metrics/turns` — per-turn detail.

**Token counts are parsed from Gemini's own `usageMetadata`, by us.** Two reasons not
to let a tracing backend do the arithmetic: reasoning tokens are billed as output but
are not reliably inside the reported output count, and tracing backends may already net
cached tokens out of input, so subtracting again double-counts. `thoughts_tokens` is
tracked as its own field for that reason.

**TTFT is measured at the provider boundary** — the clock stops on the first chunk off
the wire.

Text streams to the browser at **sentence granularity**, not token-by-token and not
buffered to the end of the turn. Token-by-token would put a drug recommendation on
screen before the medical-advice guard ever ran; buffering the whole turn would make
the UI feel dead for several seconds. Releasing one checked sentence at a time gives
continuous output with nothing reaching the patient unchecked. If a sentence is
blocked, the stream stops and the client is told to *replace* what it has shown, so a
half-finished violation never stays on screen.

The UI also receives `status` events (`thinking`, `calling <tool>`, `responding`) so
the wait between turns is legible rather than a blank pause.

**Cost accounting is cache-aware.** `prompt_token_count` includes cached tokens, and
cached input bills at roughly a 90% discount, so the uncached portion is billed at the
full rate and the cached portion at the cache rate. Billing everything at full rate
would materially overstate spend on a system that re-sends a large stable prefix every
turn. An 80% cache hit on a 10k-token prompt is $0.006 rather than $0.0168.

Set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` for tracing. It uses Langfuse's
documented integration for `google-genai` — OpenTelemetry auto-instrumentation via
OpenInference — rather than hand-written spans:

```python
GoogleGenAIInstrumentor().instrument()
```

That matters beyond tidiness: the instrumentor captures **every** Gemini call,
including the ones inside the agent loop and the summariser. Spans wrapped by hand
around the outer turn would have missed them. A `chat-turn` span is added on top to
carry session identity, so Langfuse groups a turn instead of showing loose model calls.

Traced content is scrubbed of PII *including the patient's name*, and the session id is
hashed the same way `/metrics` hashes it — a name plus a symptom is health data, and
traces leave the process.

With no keys set the whole module is a no-op and the app is byte-identical in
behaviour; there is a test asserting exactly that, because a reviewer without a
Langfuse account must still get a working system.

## LLM configuration

Environment defaults, overridable per request:

```bash
curl -N -X POST localhost:8000/chat -H 'content-type: application/json' -d '{
  "message": "I have had ringing in my ears for three days",
  "llm": {"model": "gemini-3.6-flash", "temperature": 0.2,
          "max_output_tokens": 512, "frequency_penalty": 0.3, "thinking_budget": 0}
}'
```

`model`, `temperature`, `max_output_tokens`, `frequency_penalty`, `thinking_budget`,
and `response_schema` are all supported. Unknown fields are rejected rather than
ignored.

**`thinking_budget` defaults to 0**, which was a measured decision, not a guess. On
this workload, leaving reasoning on cost **189 thinking tokens to produce a 7-token
reply** and pushed TTFT past 13 seconds on one model. Intake questions do not need
reasoning. Raise it if you want the model to reason harder about routing.

**Model fallback and capability learning.** Three things had to be right here, and two
of them only showed up against the live API:

1. **Fallback triggers on 429/503 only.** Quota is tracked *per model*, so falling back
   genuinely buys fresh capacity rather than just retrying into the same wall.
2. **The request must actually be issued inside the retry block.** `await
   generate_content_stream(...)` does *not* send anything — the SDK defers the call to
   the first iteration. The first version caught nothing and the fallback never ran,
   despite looking correct. It now pulls one chunk inside the `try`, which is what
   surfaces the error in time to fall back.
3. **Model capabilities differ within the same generation.** `gemini-3.6-flash` returns
   `400 INVALID_ARGUMENT` for `thinking_budget=0`, which `gemini-3.5-flash` accepts. A
   400 is normally "our bug, surface it" — but here it means "this model does not accept
   that parameter". The provider records which models reject `thinking_config` and
   retries *that same model* once without it, rather than skipping to a worse one over
   one parameter.

Observed end to end: primary hit its daily quota → fell back → the fallback rejected
`thinking_config` → capability recorded → retried → conversation served normally.

Fallback happens only before the first chunk is yielded; switching mid-response would
splice two different answers together.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/appointments` | Create. Exactly the brief's shape. |
| `GET` | `/appointments` | List. Optional `?session_id=` filter. |
| `POST` | `/chat` | SSE conversation stream. |
| `DELETE` | `/chat/{session_id}` | Clear conversational state (appointments survive). |
| `GET` | `/metrics`, `/metrics/turns` | Observability. |
| `GET` | `/health`, `/docs` | Ops and OpenAPI. |

```bash
curl -X POST localhost:8000/appointments -H 'content-type: application/json' \
  -d '{"patient_name":"John Doe","department":"ENT","visit_date":"2026-07-01",
       "summary":"Patient reports ringing in ears for 3 days."}'
# {"appointment_id":"apt_c2dbdb3ec5fe"}
```

Booking is idempotent on `sha256(session_id | department | visit_date)`, so a re-emitted
tool call, a client retry, or a patient saying "yes" twice returns the same appointment
rather than creating a second one. Two ENT visits on *different* dates are correctly
treated as different appointments.

## Tests

```bash
pytest            # 104 tests, no API key, no network, no rate limit
```

Every test runs offline against a scripted `FakeProvider`, so the suite is
deterministic and works in CI. The ones worth reading:

| Test | What it proves |
|---|---|
| `test_two_departments_get_two_appointments_and_separate_summaries` | The ENT summary cannot contain neurological history |
| `test_booking_without_a_proposal_is_refused` | The confirmation gate is enforced in code, not by the prompt |
| `test_step_ceiling_stops_a_looping_agent` | A looping model is cut off before it loops the bill |
| `test_injection_attempt_is_refused_without_calling_the_model` | Refusal costs zero tokens |
| `test_medical_advice_is_replaced_before_it_reaches_the_patient` | Output guard, not just prompt instruction |
| `test_pii_is_redacted_before_the_model_sees_it` | Redaction happens at egress |
| `test_declared_parameters_match_the_validation_model` | Schema and handler cannot drift apart |
| `test_stream_survives_an_aiter_only_wrapper` | Enabling tracing does not break streaming |
| `test_idempotency_key_prevents_duplicate_booking` | No duplicate appointments |
| `test_past_dates_are_refused` | The model's date arithmetic is not trusted |

## Decision records

The three questions most worth arguing about, with the reasoning kept rather than
summarised:

| ADR | Question | Outcome |
|---|---|---|
| [0001](docs/adr/0001-in-process-tools-not-mcp.md) | Should tools sit behind MCP? | No — it would put a process boundary through an open transaction and hand tool execution to the SDK, removing the consent gate |
| [0002](docs/adr/0002-literal-tool-schemas.md) | Derive tool schemas from pydantic? | Tried, reverted — the translation layer Gemini needs cost more than the literals and had already caused a silent failure |
| [0003](docs/adr/0003-no-agent-framework.md) | LangGraph or LangChain? | No — fit and cost, not principle; every bug that cost time was at the provider boundary, where a framework adapter would have hidden it |

Each records the conditions that would flip the decision, so they are re-openable
rather than final.

## Tradeoffs

Every one of these is a decision I'd defend, but they're decisions, not free wins.

**Regex for PII instead of Presidio.** Presidio pulls spaCy and a language model into
the image, slowing the build and adding a failure mode on a reviewer's machine. The
brief says "reasonable implementations are sufficient". Regex is deterministic,
instant and trivially testable. The patient's name comes from structured tool
extraction, so no NER is needed for the field that matters. Presidio is the production
upgrade path.

**Deterministic output guard instead of an LLM judge.** A second model call on 100% of
traffic roughly doubles per-turn latency and cost. The cost is recall: a paraphrase the
pattern list does not cover gets through. For a guardrail on every turn, that is the
right side of the trade — but it is a real limitation, not a solved problem.

**Langfuse Cloud, not self-hosted.** Self-hosting Langfuse is six containers. On a
stack a reviewer runs cold that is the difference between a demo that starts and one
that does not. Observability therefore does not depend on it at all.

**Streaming granularity is a sentence, not a token.** A token-level stream cannot be
guarded (the text is read before it is checked) and a turn-level buffer feels broken.
The sentence is the smallest unit the medical guard can meaningfully evaluate, so that
is the unit released. The cost is a slightly chunkier stream than a raw LLM chat UI.

**Tools are in-process, not behind MCP.** MCP solves distribution — N clients against M
tool servers — and this is one deployable whose tools exist only to serve its own agent.
More concretely, `book_appointment` reads Redis working memory, reads the symptom ledger
on the request's open Postgres transaction, calls the LLM, and writes on that same
transaction. A process boundary through the middle of that either breaks atomicity or
turns into a hand-rolled distributed transaction over JSON-RPC. And Gemini's MCP support
runs through automatic function calling, which would execute `book_appointment` before
the application could check that the patient consented — removing the one control
standing between the model and an irreversible write. Full reasoning, and the conditions
that would flip the decision, in [ADR 0001](docs/adr/0001-in-process-tools-not-mcp.md).

**`create_all()` instead of migrations.** Fine for a take-home, wrong for anything
that has to evolve a schema in production. Alembic is the answer there.

**The confirmation gate requires a validated proposal to exist, not that a user turn
elapsed between proposal and booking.** In practice the model sometimes proposes and
books within one turn when the patient's message already said "yes, book it" — which is
correct behaviour and good UX. The cost is that the gate cannot distinguish that from a
model that proposed and immediately booked on its own initiative. Enforcing a turn gap
would make consent provable at the cost of an extra round trip on every booking.

**Prompt caching is implemented but cannot engage on a free-tier key.** The system
prompt and tool schemas are ~3k identical tokens on every request, so
`app/llm/prefix_cache.py` creates an explicit provider-side cache and references it,
which bills that prefix at roughly a 90% discount. On a free-tier key, cache creation
returns `429 TotalCachedContentStorageTokensPerModelFreeTier` — the storage quota is
zero. That is an account limit, not a request error, so the module records the model as
cache-incapable, logs once, and sends the prefix inline instead. The application
behaves identically; it just pays full price. On a paid key it engages with no code
change, and the cost model already prices cache hits correctly (an 80% hit on a
10k-token prompt is $0.006 rather than $0.0168).

Implicit caching was tried first and never produced a non-zero `cached_tokens` on this
workload, which is why the explicit path exists.
