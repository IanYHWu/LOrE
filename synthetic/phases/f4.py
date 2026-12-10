"""F4: joint execution review, redundancy diagnosis, and summarization."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from ..rendering import load_prompt
from ..schema import (
    ContributionClass,
    ExecutionRecord,
    ExecutionReview,
    F4Record,
    FrontierSummary,
    RecordKey,
    RedundancyCause,
)
from ..structured import F4_RESPONSE_SCHEMA
from .f0 import _hash, _model, durable_text, parsed_mapping

PROMPT_VERSION = "f4_execution_review.v2"
CONTRIBUTION_CLASSES = {
    "new_information",
    "closes_gap",
    "correction_or_stronger",
    "independent_verification",
    "useful_negative",
    "redundant",
    "no_result",
    "flawed_execution",
}
REDUNDANCY_CAUSES = {"direction_inherent", "execution_failure", "uncertain"}


@dataclass(frozen=True)
class _ReviewPayload:
    candidate_id: str
    retain: bool
    usable: bool
    faithful: bool
    obvious_flaw: bool
    contribution: str
    redundancy_cause: str | None
    forward_rejection_supported: bool
    forward_rejection_reason: str | None
    detailed_summary: str
    rationale: str
    core_result: str


@dataclass(frozen=True)
class _LayerReviewPayload:
    reviews: list[_ReviewPayload]


def _render(template: str, **values: str) -> str:
    for name, value in values.items():
        template = template.replace(f"<<{name}>>", value)
    return template


def _value(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _json(value: Any) -> str:
    data = (
        value.to_dict()
        if hasattr(value, "to_dict")
        else (asdict(value) if is_dataclass(value) else value)
    )
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, default=str)


def _coerce_payload(parsed: Any) -> _LayerReviewPayload:
    if isinstance(parsed, _LayerReviewPayload):
        return parsed
    data = asdict(parsed) if is_dataclass(parsed) else parsed
    if not isinstance(data, Mapping):
        raise TypeError("F4 did not return a structured review object")
    reviews = []
    for item in data.get("reviews", []):
        if isinstance(item, _ReviewPayload):
            reviews.append(item)
        else:
            fields = dict(item)
            # An unrecognised contribution is normalised rather than fatal. F4
            # reviews a whole layer in one call, so rejecting the payload
            # discards every review in it and, once retries are exhausted, the
            # trajectory -- a steep price for one field where the model wrote
            # prose instead of naming a class. `other` records that it could
            # not be classified; assembly treats that as ineligible for E rows.
            if fields.get("contribution") not in CONTRIBUTION_CLASSES:
                fields["contribution"] = ContributionClass.OTHER.value
            reviews.append(_ReviewPayload(**fields))
    return _LayerReviewPayload(reviews=reviews)


def _contribution_class(value: str) -> ContributionClass:
    """Map a contribution to its class, falling back to `other`."""

    try:
        return ContributionClass(value)
    except ValueError:
        return ContributionClass.OTHER


def _validate_payload(
    payload: _LayerReviewPayload,
    executions: Sequence[ExecutionRecord],
) -> None:
    expected = [str(_value(item, "candidate_id", "")) for item in executions]
    actual = [item.candidate_id for item in payload.reviews]
    if len(actual) != len(set(actual)):
        raise ValueError("F4 returned duplicate candidate reviews")
    if set(actual) != set(expected):
        raise ValueError(f"F4 candidate mismatch: expected {expected}, got {actual}")
    for item in payload.reviews:
        if item.redundancy_cause not in REDUNDANCY_CAUSES | {None}:
            raise ValueError(f"invalid F4 redundancy cause: {item.redundancy_cause}")
        if item.contribution == "redundant" and item.redundancy_cause is None:
            raise ValueError("redundant F4 result requires a redundancy cause")
        if (
            item.forward_rejection_supported
            and not (item.forward_rejection_reason or "").strip()
        ):
            raise ValueError("supported F4 rejection requires a concrete reason")
        if (
            item.redundancy_cause == "execution_failure"
            and item.forward_rejection_supported
        ):
            raise ValueError(
                "executor-caused redundancy cannot become a forward rejection"
            )
        if item.retain and (not item.usable or not item.faithful or item.obvious_flaw):
            raise ValueError(
                "F4 cannot retain an unusable, unfaithful, or flawed result"
            )
        if item.retain and item.contribution in {
            "redundant",
            "no_result",
            "flawed_execution",
        }:
            raise ValueError(f"F4 cannot retain a {item.contribution} result")
        if item.retain and not item.detailed_summary.strip():
            raise ValueError("retained F4 result requires a detailed summary")
        if item.retain and not item.rationale.strip():
            raise ValueError("retained F4 result requires a rationale")
        if item.retain and not item.core_result.strip():
            raise ValueError("retained F4 result requires a core result")
        execution = next(
            row
            for row in executions
            if str(_value(row, "candidate_id", "")) == item.candidate_id
        )
        if _value(execution, "parse_error") and item.usable:
            raise ValueError("F4 marked a mechanically invalid execution usable")


def _should_escalate(payload: _LayerReviewPayload) -> bool:
    """Escalate ambiguous or destructive first-pass decisions."""

    return any(
        item.redundancy_cause == "uncertain"
        or (not item.retain and item.contribution in {"redundant", "flawed_execution"})
        for item in payload.reviews
    )


async def review_executions(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    executions: Sequence[ExecutionRecord],
    route: str = "f4",
    escalation_route: str | None = None,
    prompt_version: str = PROMPT_VERSION,
    seed: int | None = None,
) -> F4Record:
    """Jointly review all F3 outputs and build the next visible findings.

    An optional escalation model re-adjudicates ambiguous or deletion-causing
    first-pass decisions.  The original response is preserved in record
    metadata/raw fields rather than overwritten in storage.
    """

    if not executions:
        raise ValueError("F4 requires at least one execution")

    execution_blob = [
        {
            "candidate_id": _value(execution, "candidate_id", ""),
            "direction": _value(execution, "direction", ""),
            "usable": not bool(_value(execution, "parse_error"))
            and bool(str(_value(execution, "report", "")).strip()),
            "result": _value(
                execution,
                "report",
                _value(execution, "result_text", ""),
            ),
            "parse_error": _value(execution, "parse_error"),
        }
        for execution in executions
    ]
    template = load_prompt("f4_execution_review.txt")
    prompt = _render(
        template,
        problem=problem.strip(),
        frontier=frontier.strip(),
        executions=_json(execution_blob),
    )
    first = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=F4_RESPONSE_SCHEMA,
        validator=lambda data: _validate_payload(_coerce_payload(data), executions),
    )
    raw_first = durable_text(first)
    error = getattr(first, "error", None)
    try:
        first_payload = _coerce_payload(parsed_mapping(first))
        _validate_payload(first_payload, executions)
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        return F4Record(
            key=key,
            reviews=[],
            raw_output=raw_first,
            initial_raw_output=raw_first,
            model=_model(first, route, seed),
            parse_error=error or str(exc),
            input_hash=_hash(
                {
                    "problem": problem,
                    "frontier": frontier,
                    "executions": execution_blob,
                    "prompt": prompt_version,
                    "route": route,
                }
            ),
        )

    chosen_result = first
    payload = first_payload
    escalated = False
    if escalation_route and _should_escalate(first_payload):
        escalation_prompt = (
            prompt + "\n\nA first-pass reviewer returned the following decision. "
            "Independently adjudicate it, paying special attention to false "
            "redundancy deletions, stronger results, useful verification, and "
            "direction-inherent versus executor-caused failures:\n"
            + _json(asdict(first_payload))
        )
        second = await router.generate(
            escalation_route,
            [{"role": "user", "content": escalation_prompt}],
            seed=None if seed is None else seed + 1,
            response_schema=F4_RESPONSE_SCHEMA,
            validator=lambda data: _validate_payload(_coerce_payload(data), executions),
        )
        try:
            payload = _coerce_payload(parsed_mapping(second))
            _validate_payload(payload, executions)
        except Exception as exc:  # noqa: BLE001 - preserve escalation parse failures
            return F4Record(
                key=key,
                reviews=[],
                raw_output=durable_text(second),
                initial_raw_output=raw_first,
                escalated=True,
                model=_model(
                    second, escalation_route, None if seed is None else seed + 1
                ),
                parse_error=getattr(second, "error", None) or str(exc),
                input_hash=_hash(
                    {
                        "problem": problem,
                        "frontier": frontier,
                        "executions": execution_blob,
                        "prompt": prompt_version,
                        "route": route,
                        "escalation_route": escalation_route,
                    }
                ),
            )
        chosen_result = second
        escalated = True

    execution_by_id = {
        str(_value(execution, "candidate_id", "")): execution
        for execution in executions
    }
    reviews: list[ExecutionReview] = []
    for item in payload.reviews:
        execution = execution_by_id[item.candidate_id]
        execution_key = _value(execution, "key")
        summary = None
        if item.retain:
            direction_idx = int(_value(execution_key, "direction_idx", 0))
            suffix = (
                chr(ord("a") + direction_idx)
                if 0 <= direction_idx < 26
                else f"d{direction_idx}"
            )
            summary = FrontierSummary(
                exploration_id=f"{key.layer_idx}{suffix}",
                layer_idx=key.layer_idx,
                direction_idx=direction_idx,
                candidate_id=item.candidate_id,
                direction=str(_value(execution, "direction", "")),
                detailed_summary=item.detailed_summary.strip(),
                rationale=item.rationale.strip(),
                core_result=item.core_result.strip(),
            )
        reviews.append(
            ExecutionReview(
                candidate_id=item.candidate_id,
                direction_idx=int(_value(execution_key, "direction_idx", 0)),
                usable=item.usable,
                faithful=item.faithful,
                obvious_flaw=item.obvious_flaw,
                contribution=_contribution_class(item.contribution),
                retain=item.retain,
                redundancy_cause=RedundancyCause(
                    item.redundancy_cause or "not_applicable"
                ),
                forward_rejection_supported=item.forward_rejection_supported,
                forward_rejection_reason=(item.forward_rejection_reason or "").strip(),
                summary=summary,
            )
        )

    input_hash = _hash(
        {
            "problem": problem,
            "frontier": frontier,
            "executions": execution_blob,
            "prompt_version": prompt_version,
            "route": route,
            "escalation_route": escalation_route,
            "seed": seed,
        }
    )
    chosen_route = escalation_route if escalated and escalation_route else route
    chosen_seed = (None if seed is None else seed + 1) if escalated else seed
    return F4Record(
        key=key,
        reviews=reviews,
        raw_output=getattr(chosen_result, "text", "") or "",
        initial_raw_output=raw_first,
        escalated=escalated,
        model=_model(chosen_result, chosen_route, chosen_seed),
        parse_error=getattr(chosen_result, "error", None),
        input_hash=input_hash,
    )


def retry_candidate_ids(review: F4Record) -> tuple[str, ...]:
    """Return candidates eligible for one fresh-seed execution retry."""

    candidates: list[str] = []
    for item in _value(review, "reviews", ()):
        contribution = _value(item, "contribution", _value(item, "contribution_class"))
        cause = _value(item, "redundancy_cause")
        contribution = getattr(contribution, "value", contribution)
        cause = getattr(cause, "value", cause)
        if not _value(item, "retain", False) and (
            contribution == "flawed_execution" or cause == "execution_failure"
        ):
            candidates.append(str(_value(item, "candidate_id", "")))
    return tuple(candidates)


run_f4 = review_executions


__all__ = ["retry_candidate_ids", "review_executions", "run_f4"]
