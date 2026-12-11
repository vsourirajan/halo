"""JSON-schema grading for structured-output rows, matching NeMo-Gym's structured_outputs verifier: the schema is made
strict (every listed property required, no additional properties), the whole response must parse as one JSON value,
and it must validate under Draft 2020-12 without format assertions."""

from __future__ import annotations

import copy
import json
from typing import Any

from jsonschema import Draft202012Validator


def strict_schema(schema: Any) -> Any:
    """A copy of ``schema`` in which every object listing ``properties`` requires all of them and allows no others."""
    schema = copy.deepcopy(schema)
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                node["required"] = list(props)
                node["additionalProperties"] = False
                stack.extend(props.values())
                stack.extend(v for k, v in node.items() if k != "properties")
            else:
                stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return schema


def json_schema_reward(response: str, schema: str | dict[str, Any]) -> float:
    """1.0 when the response is exactly one JSON value valid under the strict schema, else 0.0."""
    if not response or not response.strip():
        return 0.0
    validator = Draft202012Validator(strict_schema(json.loads(schema) if isinstance(schema, str) else schema))
    try:
        instance = json.loads(response)
    except json.JSONDecodeError:
        return 0.0
    return float(validator.is_valid(instance))
