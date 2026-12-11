#!/usr/bin/env python
"""JSON-schema grading matches NeMo-Gym's structured_outputs verifier: strict schema, whole response as one JSON
value, Draft 2020-12 validation without format assertions."""

import json

import pytest

from halo.environments.tasks.drug_discovery_grader import drug_discovery_reward
from halo.environments.tasks.structured_output import json_schema_reward, strict_schema

_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 2},
        "visit": {
            "type": "object",
            "properties": {"date": {"type": "string", "format": "date"}, "rooms": {"type": "integer", "minimum": 1}},
        },
        "tags": {"type": "array", "items": {"type": "string", "enum": ["urgent", "routine"]}, "minItems": 1},
    },
    "required": ["name"],
}
_VALID = {"name": "Ana", "visit": {"date": "2024-03-15", "rooms": 2}, "tags": ["routine"]}


def test_strict_schema_requires_every_listed_property_and_forbids_others():
    strict = strict_schema(_SCHEMA)
    assert strict["required"] == ["name", "visit", "tags"] and strict["additionalProperties"] is False
    assert strict["properties"]["visit"]["required"] == ["date", "rooms"]
    assert _SCHEMA["required"] == ["name"]


def test_strict_schema_does_not_corrupt_a_property_named_properties():
    schema = {"type": "object", "properties": {"properties": {"type": "string"}, "id": {"type": "integer"}}}
    strict = strict_schema(schema)
    assert strict["required"] == ["properties", "id"]
    assert strict["additionalProperties"] is False
    assert "required" not in strict["properties"]
    assert "additionalProperties" not in strict["properties"]
    assert json_schema_reward(json.dumps({"properties": "ok", "id": 1}), schema) == 1.0


@pytest.mark.parametrize(
    ("response", "reward"),
    [
        (json.dumps(_VALID), 1.0),
        ("\n" + json.dumps(_VALID, indent=2) + "\n", 1.0),
        (json.dumps({**_VALID, "visit": {"date": "not a date", "rooms": 2}}), 1.0),
        (json.dumps({"name": "Ana", "tags": ["routine"]}), 0.0),
        (json.dumps({**_VALID, "visit": {"date": "2024-03-15"}}), 0.0),
        (json.dumps({**_VALID, "extra": True}), 0.0),
        (json.dumps({**_VALID, "tags": ["someday"]}), 0.0),
        (json.dumps({**_VALID, "visit": {"date": "2024-03-15", "rooms": 0}}), 0.0),
        (f"```json\n{json.dumps(_VALID)}\n```", 0.0),
        (f"Here it is: {json.dumps(_VALID)}", 0.0),
        ("", 0.0),
    ],
)
def test_json_schema_reward(response, reward):
    assert json_schema_reward(response, json.dumps(_SCHEMA)) == reward


def test_drug_discovery_dispatches_json_schema_rows():
    contract = {"grading_mode": "json_schema"}
    assert drug_discovery_reward(json.dumps(_VALID), json.dumps(_SCHEMA), contract) == 1.0
    assert drug_discovery_reward("{}", json.dumps(_SCHEMA), contract) == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
