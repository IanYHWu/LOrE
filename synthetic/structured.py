"""Strict response schemas shared by GPT routes and phase validators."""

from __future__ import annotations

from typing import Any


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Validate the deliberately small JSON-Schema subset used by v4.

    This keeps hosted vLLM JSON-mode responses at the same type boundary as
    OpenAI Structured Outputs without adding a runtime dependency.
    """

    declared = schema.get("type")
    allowed = declared if isinstance(declared, list) else [declared]
    if declared is not None:
        matches = False
        for kind in allowed:
            if (
                kind == "null"
                and value is None
                or kind == "object"
                and isinstance(value, dict)
                or kind == "array"
                and isinstance(value, list)
                or kind == "string"
                and isinstance(value, str)
                or kind == "boolean"
                and isinstance(value, bool)
                or kind == "integer"
                and isinstance(value, int)
                and not isinstance(value, bool)
                or kind == "number"
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                matches = True
        if not matches:
            raise ValueError(f"{path} has the wrong JSON type; expected {allowed}")

    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} is not one of the allowed values")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError(f"{path} is below its minimum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ValueError(f"{path} is below its exclusive minimum")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - set(value)
        if missing:
            raise ValueError(f"{path} is missing required fields: {sorted(missing)}")
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(properties)
            if extra:
                raise ValueError(f"{path} has unexpected fields: {sorted(extra)}")
        for key, child in value.items():
            if key in properties:
                validate_schema(child, properties[key], f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            validate_schema(item, schema["items"], f"{path}[{index}]")


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


STRING = {"type": "string"}
BOOLEAN = {"type": "boolean"}
STRING_ARRAY = {"type": "array", "items": STRING}
NULLABLE_STRING = {"type": ["string", "null"]}


F0_RESPONSE_SCHEMA = _object(
    {
        "validity": {"type": "string", "enum": ["valid", "invalid", "uncertain"]},
        "validity_issues": STRING_ARRAY,
        "checklist": {
            "type": "array",
            "items": _object(
                {
                    "item_id": STRING,
                    "obligation": STRING,
                    "importance": {
                        "type": "string",
                        "enum": ["required", "optional"],
                    },
                    "acceptable_evidence": STRING_ARRAY,
                    "verification_needed": BOOLEAN,
                }
            ),
        },
    }
)


F1_RESPONSE_SCHEMA = _object(
    {
        "assessment": _object(
            {
                "last_layer_assessment": STRING_ARRAY,
                "current_strategies": STRING_ARRAY,
                "open_questions_and_unknowns": STRING_ARRAY,
                "claims_needing_verification": STRING_ARRAY,
            }
        ),
        "candidates": {
            "type": "array",
            "items": _object(
                {
                    "candidate_id": STRING,
                    "direction": STRING,
                    "candidate_type": {
                        "type": "string",
                        "enum": ["explore", "develop", "verify"],
                    },
                    "target": STRING,
                    "why_valuable": STRING,
                }
            ),
        },
    }
)


F2_RESPONSE_SCHEMA = _object(
    {
        "assessments": {
            "type": "array",
            "items": _object(
                {
                    "candidate_id": STRING,
                    "decision": {"type": "string", "enum": ["pass", "fail"]},
                    "rank": {"type": "integer", "minimum": 1},
                    "overlaps_with": STRING_ARRAY,
                    "expected_information_value": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "critique": STRING,
                    "reasoning": STRING,
                }
            ),
        }
    }
)


F4_RESPONSE_SCHEMA = _object(
    {
        "reviews": {
            "type": "array",
            "items": _object(
                {
                    "candidate_id": STRING,
                    "retain": BOOLEAN,
                    "usable": BOOLEAN,
                    "faithful": BOOLEAN,
                    "obvious_flaw": BOOLEAN,
                    "contribution": {
                        "type": "string",
                        "description": (
                            "one of: new_information, closes_gap, "
                            "correction_or_stronger, independent_verification, "
                            "useful_negative, redundant, no_result, flawed_execution"
                        ),
                    },
                    "redundancy_cause": {
                        "type": ["string", "null"],
                        "enum": [
                            "direction_inherent",
                            "execution_failure",
                            "uncertain",
                            None,
                        ],
                    },
                    "forward_rejection_supported": BOOLEAN,
                    "forward_rejection_reason": NULLABLE_STRING,
                    "detailed_summary": STRING,
                    "rationale": STRING,
                    "core_result": STRING,
                }
            ),
        },
    }
)


F5_RESPONSE_SCHEMA = _object(
    {
        "checklist": {
            "type": "array",
            "items": _object(
                {
                    "item_id": STRING,
                    "status": {
                        "type": "string",
                        "enum": ["present", "partial", "missing", "not_applicable"],
                    },
                    "supporting_exploration_ids": STRING_ARRAY,
                    "adequately_verified": BOOLEAN,
                    "explanation": STRING,
                }
            ),
        },
        "major_unverified_claims": STRING_ARRAY,
        "decision": {"type": "string", "enum": ["terminate", "continue"]},
        "reason": STRING,
        "priority_item_id": NULLABLE_STRING,
    }
)


GUIDED_RESPONSE_SCHEMA = _object(
    {
        "direction": STRING,
        "candidate_type": {
            "type": "string",
            "enum": ["explore", "develop", "verify"],
        },
        "target": STRING,
        "rationale": STRING,
    }
)
