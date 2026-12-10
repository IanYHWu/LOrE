"""F0 problem/rubric validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from ..parsing import extract_json
from ..schema import ChecklistItem, F0Record, ModelMetadata, RecordKey, Validity
from ..structured import F0_RESPONSE_SCHEMA

PROMPT = Path(__file__).parents[1] / "prompts" / "f0_problem_rubric.txt"
PROMPT_VERSION = "f0_problem_rubric.v1"


def render_template(path: Path, **values: object) -> str:
    text = path.read_text(encoding="utf-8")
    for name, value in values.items():
        text = text.replace("{" + name + "}", str(value))
    return text


def durable_text(result: Any) -> str:
    """Text to store for a call, falling back to a failed attempt's output.

    When every attempt fails the router returns no `text`, so a record used to
    keep the error and nothing about what the model actually said. `failed_text`
    carries the last attempt so the failure can be diagnosed.
    """

    return (getattr(result, "text", "") or "") or (
        getattr(result, "failed_text", "") or ""
    )


def parsed_mapping(result: Any) -> dict[str, Any]:
    parsed = getattr(result, "parsed", None)
    if isinstance(parsed, dict):
        return parsed
    if parsed is not None and is_dataclass(parsed):
        return asdict(parsed)
    return extract_json(getattr(result, "text", ""))


def _hash(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _model(result: Any, route: str, seed: int | None) -> ModelMetadata:
    sampling = dict(getattr(result, "sampling_params", {}) or {})
    sampling.setdefault("seed", seed)
    return ModelMetadata(
        call_id=getattr(result, "call_id", ""),
        route=route,
        provider=getattr(result, "provider", ""),
        model=getattr(result, "model", ""),
        sampling_params=sampling,
        attempts=getattr(result, "attempts", 1),
        usage_available=bool(getattr(result, "usage_available", False)),
        usage_estimated=bool(getattr(result, "usage_estimated", False)),
        usage_incomplete=bool(getattr(result, "usage_incomplete", False)),
        input_tokens=int(getattr(result, "input_tokens", 0) or 0),
        cached_input_tokens=int(getattr(result, "cached_input_tokens", 0) or 0),
        output_tokens=int(getattr(result, "output_tokens", 0) or 0),
        reasoning_tokens=int(getattr(result, "reasoning_tokens", 0) or 0),
        total_tokens=int(getattr(result, "total_tokens", 0) or 0),
        latency_s=float(getattr(result, "latency_s", 0.0) or 0.0),
        queue_time_s=float(getattr(result, "queue_time_s", 0.0) or 0.0),
        attempt_latencies_s=list(getattr(result, "attempt_latencies_s", []) or []),
    )


def _validate_data(
    data: dict[str, Any],
) -> tuple[Validity, list[ChecklistItem]]:
    validity = Validity(str(data.get("validity", "")).lower())
    items = [ChecklistItem.from_dict(item) for item in data.get("checklist", [])]
    ids = [x.item_id for x in items]
    if validity is Validity.VALID and not items:
        raise ValueError("valid F0 result requires a non-empty checklist")
    if any(not x for x in ids) or len(ids) != len(set(ids)):
        raise ValueError("checklist IDs must be unique")
    if any(not x.obligation.strip() for x in items):
        raise ValueError("checklist obligations must be non-empty")
    return validity, items


async def run_f0(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    rubric: str,
    route: str = "f0",
    seed: int | None = None,
) -> F0Record:
    prompt = render_template(PROMPT, problem=problem, rubric=rubric)
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=F0_RESPONSE_SCHEMA,
        validator=lambda data: _validate_data(data),
    )
    raw = durable_text(result)
    error = getattr(result, "error", None)
    try:
        data = parsed_mapping(result)
        validity, items = _validate_data(data)
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        validity = Validity.UNCERTAIN
        items = []
        data = {}
        error = error or str(exc)
    return F0Record(
        key=key,
        problem=problem,
        rubric=rubric,
        validity=validity,
        validity_issues=list(data.get("validity_issues", [])),
        checklist=items,
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "rubric": rubric,
                "prompt": PROMPT_VERSION,
                "route": route,
            }
        ),
    )
