# ADR 0002 — Tool schemas are written literally, not derived

**Status:** Accepted · 2026-08-19 · Supersedes an attempt to derive them

## Context

The five tool schemas in `app/agent/tools.py` were originally hand-written JSON
dicts. That is verbose, and it allows drift: a parameter renamed in the handler
leaves a stale name in the advertised schema, and nothing catches it.

A production agent in the same domain (46 tools, four model providers, no MCP)
derives its schemas from zod types colocated with the executor. We tried the
Python equivalent: pydantic models as the single source of truth, converted to
Gemini `FunctionDeclaration`s.

## Decision

**Reverted. Schemas are written out literally.** pydantic models are kept for
*validating* incoming arguments, and a test pins the two together.

## Why the derivation was reverted

### The pattern does not port

zod derivation is cheap in the TypeScript SDK because the SDK consumes zod
natively — there is no translation step. Gemini's Python SDK has no equivalent,
and Gemini accepts only a subset of JSON Schema. pydantic hoists enums into
`$defs` and refers to them with `$ref`, which Gemini does not resolve. Making
derivation work therefore required a translation layer that the reference
implementation never needed. We copied the shape without the thing that made it
cheap.

### It cost more than it saved

| | Lines |
|---|---|
| Converter (`tool_schema.py`) | 79 |
| Snapshot tests to make the converter safe | 102 |
| **Machinery existing only to enable derivation** | **181** |
| Hand-written dicts it replaced | ~160 |

The change was justified as removing ~160 lines. It added, and spread the tool
definitions across three files instead of one.

### The translation layer is a demonstrated failure surface

Not theoretical. A dangling `$ref` from stripped `$defs` silently broke
doctor-summary generation in this project: the exception was swallowed and every
appointment received the plain-text fallback instead of a structured summary,
until a live booking exposed it.

### One claimed advantage was never real

"Stops the department enum being hand-copied into three tool definitions" — the
original already built it from the source enum:

```python
_DEPARTMENTS = [d.value for d in Department]
```

### Explicitness has real value here

Tool design is a graded concern on this project. A literal dict **is** what the
model receives; a reader can verify it directly. A derived schema is one
transformation away, so debugging a tool-accuracy problem becomes "what did
pydantic emit, and what did the converter do to it."

## What was kept from the attempt

- **pydantic models** (`tool_defs.py`) validate arguments at the boundary,
  replacing hand-rolled parsing in each handler.
- **Actionable error messages.** pydantic's default (`"invalid character in
  year"`) is less useful to a model than `"Use YYYY-MM-DD."`, so error types are
  mapped to recovery hints. The model has to be able to correct itself from that
  string.
- **`tests/test_tool_declarations.py`** — asserts the declared parameter set and
  `required` list match the pydantic model exactly. This is the drift protection
  the derivation was for, at roughly a fifth of the cost and with no
  transformation between definition and wire format.

## Consequences

- Schemas are verbose. Accepted deliberately: they are read more than written.
- Drift is caught by test rather than made impossible by construction. For a
  project of this size that is the better trade; for a long-lived codebase with
  many more tools the calculus would shift back.

## When to revisit

If the tool count grows past roughly twenty, the literals stop being readable and
generation starts paying for itself — but only alongside a snapshot test of the
emitted schema, which is what makes the transformation safe.
