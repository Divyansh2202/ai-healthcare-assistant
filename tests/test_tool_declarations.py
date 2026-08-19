"""Keep the literal schemas honest.

The schemas in tools.py are written out by hand, so that what a reader sees is
exactly what Gemini receives. The cost of that choice is drift: a parameter
could be renamed in the pydantic model and left stale in the declaration.

These tests remove that risk for a fraction of what a code-generation layer
cost. (Deriving the schemas was tried and reverted -- see docs/adr/0002.)
"""

from __future__ import annotations

import json

import pytest

from app.agent.schemas import Department, Severity
from app.agent.tools import TOOLS, tool_declarations

DECLARATIONS = {d["name"]: d for d in tool_declarations()}


def test_the_expected_tools_are_declared():
    assert set(DECLARATIONS) == {
        "record_symptom", "retract_symptom", "propose_booking",
        "book_appointment", "list_appointments",
    }


@pytest.mark.parametrize("spec", TOOLS, ids=lambda s: s.name)
def test_declared_parameters_match_the_validation_model(spec):
    """The drift check: schema keys and model fields must be the same set."""
    declared = set(spec.parameters.get("properties", {}))
    modelled = set(spec.args_model.model_fields)
    assert declared == modelled, (
        f"{spec.name}: declared {sorted(declared)} but model has {sorted(modelled)}"
    )


@pytest.mark.parametrize("spec", TOOLS, ids=lambda s: s.name)
def test_required_matches_the_fields_without_defaults(spec):
    declared = set(spec.parameters.get("required", []))
    actually_required = {
        name for name, field in spec.args_model.model_fields.items() if field.is_required()
    }
    assert declared == actually_required, f"{spec.name}: required set disagrees with the model"


@pytest.mark.parametrize("spec", TOOLS, ids=lambda s: s.name)
def test_every_parameter_is_described_and_typed(spec):
    assert spec.description.strip()
    for name, prop in spec.parameters.get("properties", {}).items():
        assert prop.get("type"), f"{spec.name}.{name} has no type"
        assert prop.get("description"), f"{spec.name}.{name} has no description"


def test_enums_track_their_source_enum():
    for tool in ("record_symptom", "propose_booking", "book_appointment"):
        enum = DECLARATIONS[tool]["parameters"]["properties"]["department"]["enum"]
        assert enum == [d.value for d in Department]
    severity = DECLARATIONS["record_symptom"]["parameters"]["properties"]["severity"]["enum"]
    assert severity == [s.value for s in Severity]


def test_schemas_stay_in_geminis_dialect():
    """No JSON Schema constructs Gemini cannot resolve."""
    blob = json.dumps(tool_declarations())
    for forbidden in ("$ref", "$defs", "$schema", "anyOf", "allOf"):
        assert forbidden not in blob


def test_declarations_are_byte_stable_across_calls():
    """They sit in the cached prompt prefix; instability would kill cache hits."""
    assert json.dumps(tool_declarations()) == json.dumps(tool_declarations())
