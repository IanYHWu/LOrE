"""Deferred natural MR and termination target synthesis."""

from __future__ import annotations

import json
import re
from typing import Any

from .parsing import extract_json, stable_hash
from .rendering import (
    assemble_mr_target,
    assemble_termination_target,
    load_prompt,
)
from .schema import (
    F1Record,
    F2Record,
    F4Record,
    F5Record,
    ModelMetadata,
    MRTargetRecord,
    PassFail,
    RecordKey,
    RedundancyCause,
    TerminationTargetRecord,
)

# v4: deliberate in F1's proposal order rather than F2 rank order.  The bump is
# what actually forces regeneration -- the ordering fix lives in code, not in a
# prompt file or an input, so `input_hash`, `prompt_hash`, `config_hash` and
# `route_hash` were all unchanged by it and every cached MR record would have
# been reused.  The run would have looked like it worked and changed nothing.
MR_SYNTHESIS_VERSION = "mr_target.v4"
TERMINATION_SYNTHESIS_VERSION = "termination_target.v2"

# An extra key is not a reason to discard a good stocktake. The model
# occasionally volunteers something like `last_layer_notes` alongside the
# required prose; under `additionalProperties: false` that threw away the whole
# response and burned all four attempts on output that was otherwise fine.
# Only `stocktake` is ever read, so anything else is ignored rather than fatal.
_STOCKTAKE_SCHEMA = {
    "type": "object",
    "properties": {"stocktake": {"type": "string"}},
    "required": ["stocktake"],
}
_DIRECTION_FRAGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "continuation": {"type": "string"},
        "candidate_id": {"type": "string"},
        "disposition": {
            "type": "string",
            "enum": ["selected", "rejected"],
        },
    },
    "required": ["continuation", "candidate_id", "disposition"],
    "additionalProperties": False,
}

_PRIVILEGED_PROVENANCE_RE = re.compile(
    r"\b(?:rubric|checklist|teacher|hidden guidance|source_item_id|"
    r"priority_item_id|guided candidate|pass/fail label|reviewer)\b",
    re.IGNORECASE,
)


def _durable_text(result: Any) -> str:
    """Text for the record, falling back to a failed attempt's output.

    On total failure the router returns no `text`; the final attempt is carried
    in `failed_text`.  Reading only `text` here is why MR failures stored an
    error and nothing about what the model actually returned.
    """

    return (getattr(result, "text", "") or "") or (
        getattr(result, "failed_text", "") or ""
    )


def _parsed(result: Any) -> dict[str, Any]:
    parsed = getattr(result, "parsed", None)
    return (
        parsed
        if isinstance(parsed, dict)
        else extract_json(getattr(result, "text", ""))
    )


def _validate_stocktake(data: dict[str, Any]) -> None:
    stocktake = str(data.get("stocktake", ""))
    words = stocktake.split()
    if len(words) < 80:
        raise ValueError("MR stocktake is too short to be a detailed state assessment")
    if _PRIVILEGED_PROVENANCE_RE.search(stocktake):
        raise ValueError("MR stocktake mentions privileged pipeline provenance")


def _validate_direction_fragment(
    data: dict[str, Any], candidate_id: str, disposition: str
) -> None:
    continuation = str(data.get("continuation", ""))
    if len(continuation.split()) < 70:
        raise ValueError(
            "MR direction fragment is too short to be detailed visible reasoning"
        )
    if _PRIVILEGED_PROVENANCE_RE.search(continuation):
        raise ValueError("MR deliberation mentions privileged pipeline provenance")
    if str(data.get("candidate_id", "")) != candidate_id:
        raise ValueError("MR direction fragment returned the wrong candidate ID")
    if str(data.get("disposition", "")) != disposition:
        raise ValueError("MR direction fragment returned the wrong disposition")


def _render(template: str, **values: Any) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def _json(value: Any) -> str:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


# Record bookkeeping that must never appear in a model-facing prompt.
#
# `to_dict()` exists for the append-only store, so it carries `schema_version`,
# `record_type`, the record key, model metadata, the input hash and the raw
# provider text.  Serialising a record straight into a prompt shows the model
# all of it, and the model reasonably mirrors the structure it is shown: the
# stocktake started returning `schema_version`, which the response schemas
# reject under `additionalProperties: false`, so the call failed validation and
# burned its whole retry budget on a 28k-token generation.
#
# Raw provider text is dropped for a second reason: the structured fields
# already carry the content, so echoing `raw_output` only duplicates it and
# drags private reasoning into a prompt that is meant to see an assessment.
_PROMPT_INTERNAL_FIELDS = frozenset(
    {
        "schema_version",
        "record_type",
        "key",
        "model",
        "input_hash",
        "parse_error",
        "raw_output",
        "initial_raw_output",
        "confirmation_used",
        "guided_item_id",
        "guided_diagnostic",
    }
)


def _strip_internal(value: Any) -> Any:
    """Recursively drop storage bookkeeping.

    Stripping only the top level is not enough: nested records carry their own
    ``schema_version``/``record_type``, so an F5 checklist would still show the
    model the very fields it then echoes back.
    """

    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, dict):
        return {
            k: _strip_internal(v)
            for k, v in value.items()
            if k not in _PROMPT_INTERNAL_FIELDS
        }
    if isinstance(value, list):
        return [_strip_internal(v) for v in value]
    return value


def _prompt_json(value: Any) -> str:
    """Serialise a record for a prompt without its storage bookkeeping."""

    return json.dumps(
        _strip_internal(value), ensure_ascii=False, indent=2, sort_keys=True
    )


def _metadata(result: Any, route: str) -> ModelMetadata:
    return ModelMetadata(
        call_id=getattr(result, "call_id", ""),
        route=route,
        provider=getattr(result, "provider", ""),
        model=getattr(result, "model", ""),
        sampling_params=getattr(result, "sampling_params", {}) or {},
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


def _direction_plans(
    f1: F1Record,
    f2: F2Record,
    f4: F4Record,
) -> list[dict[str, Any]]:
    review_by_id = {row.candidate_id: row for row in f4.reviews}
    assessment_by_id = {row.candidate_id: row for row in f2.assessments}
    plans: list[dict[str, Any]] = []

    # Deliberate in the order F1 proposed the directions, NOT in F2 rank order.
    # Rank encodes the decision, so ranking sorted the narrative by disposition:
    # every kept direction came before every discarded one in 96.1% of layers,
    # against 39.8% in F1's own order. That teaches position instead of
    # judgement -- keep whatever you thought of first, discard whatever came
    # last. F1's order keeps the honest signal (a planner does tend to propose
    # its stronger ideas earlier: mean normalised position 0.39 for kept vs 0.69
    # for discarded) without inflating it into a rule, and unlike a shuffle it
    # reflects how the directions were actually produced.
    for candidate in f1.candidates:
        assessment = assessment_by_id.get(candidate.candidate_id)
        if assessment is None:
            continue
        review = review_by_id.get(candidate.candidate_id)
        forward_rejected = bool(
            review
            and review.redundancy_cause is RedundancyCause.DIRECTION_INHERENT
            and review.forward_rejection_supported
            and review.forward_rejection_reason.strip()
        )
        disposition = (
            "selected"
            if assessment.decision is PassFail.PASS and not forward_rejected
            else "rejected"
        )
        reasoning = assessment.reasoning or assessment.critique
        if forward_rejected:
            reasoning = review.forward_rejection_reason
        plans.append(
            {
                "candidate": candidate,
                "disposition": disposition,
                "assessment": {
                    "candidate_id": assessment.candidate_id,
                    "decision": disposition,
                    "rank": assessment.rank,
                    "overlaps_with": list(assessment.overlaps_with),
                    "expected_information_value": assessment.expected_information_value,
                    "critique": assessment.critique,
                    "reasoning": reasoning,
                },
            }
        )
    return plans


def _planning_safe_f1(f1: F1Record) -> dict[str, Any]:
    """Strip audit-only guided provenance from the deferred-writer prompt."""

    return {
        "assessment": f1.assessment.to_dict(),
        "candidates": [candidate.planning_dict() for candidate in f1.candidates],
    }


async def synthesize_mr_target(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier_before: str,
    f1: F1Record,
    f2: F2Record,
    f4: F4Record,
    search_context: str = "",
    stocktake_route: str = "mr_stocktake",
    deliberation_route: str = "mr_deliberation",
    seed: int | None = None,
) -> MRTargetRecord:
    """Write a stocktake, then one sequential CoT continuation per direction."""

    plans = _direction_plans(f1, f2, f4)
    selected = [row["candidate"] for row in plans if row["disposition"] == "selected"]
    rejected = [row["candidate"] for row in plans if row["disposition"] == "rejected"]
    if not selected:
        raise ValueError("cannot synthesize an MR target without a retained direction")

    stocktake_prompt = _render(
        load_prompt("mr_stocktake.txt"),
        problem=problem,
        frontier=frontier_before,
        state_assessment=_prompt_json(f1.assessment),
        search_context=search_context.strip()
        or "No additional search-budget guidance.",
    )
    first = await router.generate(
        stocktake_route,
        [{"role": "user", "content": stocktake_prompt}],
        seed=seed,
        response_schema=_STOCKTAKE_SCHEMA,
        validator=_validate_stocktake,
    )
    stocktake_raw = _durable_text(first)
    try:
        stocktake_data = _parsed(first)
        _validate_stocktake(stocktake_data)
        stocktake = str(stocktake_data["stocktake"]).strip()
    except (KeyError, TypeError, ValueError) as exc:
        stocktake = ""
        stocktake_error = str(exc)
    if not getattr(first, "ok", True) or not stocktake:
        return MRTargetRecord(
            key=key,
            stocktake=stocktake,
            deliberation="",
            selected_candidate_ids=[row.candidate_id for row in selected],
            rejected_candidate_ids=[row.candidate_id for row in rejected],
            assistant_target="",
            stocktake_model=_metadata(first, stocktake_route),
            failure_raw_output=_durable_text(first),
            parse_error=getattr(first, "error", None)
            or locals().get("stocktake_error")
            or "empty stocktake",
        )

    existing_cot = stocktake
    fragments: list[dict[str, Any]] = []
    fragment_models: list[ModelMetadata] = []
    dropped: list[str] = []
    failure_raw = ""
    # Every attempt's full response, successes included -- the parsed fields
    # below keep only the JSON payload.
    deliberation_raws: list[str] = []
    error: str | None = None
    for index, plan in enumerate(plans):
        candidate = plan["candidate"]
        disposition = plan["disposition"]
        deliberation_prompt = _render(
            load_prompt("mr_deliberation.txt"),
            problem=problem,
            frontier=frontier_before,
            stocktake=stocktake,
            existing_cot=existing_cot,
            current_direction=_json(candidate.planning_dict()),
            why_valuable=candidate.why_valuable,
            f2_assessment=_json(plan["assessment"]),
            disposition=disposition,
        )
        result = await router.generate(
            deliberation_route,
            [{"role": "user", "content": deliberation_prompt}],
            seed=None if seed is None else seed + index + 1,
            response_schema=_DIRECTION_FRAGMENT_SCHEMA,
            validator=lambda data, candidate_id=candidate.candidate_id, disposition=disposition: (
                _validate_direction_fragment(data, candidate_id, disposition)
            ),
        )
        fragment_models.append(_metadata(result, deliberation_route))
        deliberation_raws.append(_durable_text(result))
        continuation = ""
        failure: str | None = None
        try:
            fragment_data = _parsed(result)
            _validate_direction_fragment(
                fragment_data, candidate.candidate_id, disposition
            )
            continuation = str(fragment_data["continuation"]).strip()
        except (KeyError, TypeError, ValueError) as exc:
            failure = getattr(result, "error", None) or str(exc)
        if not getattr(result, "ok", True) or not continuation:
            failure = (
                failure or getattr(result, "error", None) or "empty direction fragment"
            )
            failure_raw = failure_raw or _durable_text(result)
            if disposition == "rejected":
                # A rejected candidate contributes prose and nothing else: no
                # `<direction>` block, no execution, no frontier entry. Dropping
                # it after its retries are exhausted leaves a passage that reads
                # as though it was never raised, which is preferable to losing
                # the whole layer over one fragment.
                dropped.append(candidate.candidate_id)
                continue
            # A selected candidate cannot be dropped the same way. It was
            # executed, and F4 may have retained its summary into the next
            # layer's visible frontier, so omitting its `<direction>` block
            # would leave the following turn showing an exploration this turn
            # never proposed.
            error = failure
            break
        fragments.append(
            {
                "candidate_id": candidate.candidate_id,
                "disposition": disposition,
                "continuation": continuation,
            }
        )
        existing_cot = f"{existing_cot}\n\n{continuation}".strip()

    deliberation = "\n\n".join(row["continuation"] for row in fragments)
    written = {row["candidate_id"] for row in fragments}
    selected = [row for row in selected if row.candidate_id in written]
    rejected = [row for row in rejected if row.candidate_id in written]
    target = ""
    if error is None and len(fragments) == len(plans) - len(dropped):
        try:
            target = assemble_mr_target(
                stocktake,
                deliberation,
                [row.direction for row in selected],
            )
        except ValueError as exc:
            error = str(exc)
    last_model = fragment_models[-1] if fragment_models else ModelMetadata()
    return MRTargetRecord(
        key=key,
        stocktake=stocktake,
        deliberation=deliberation,
        stocktake_raw_output=stocktake_raw,
        deliberation_raw_outputs=deliberation_raws,
        selected_candidate_ids=[row.candidate_id for row in selected],
        rejected_candidate_ids=[row.candidate_id for row in rejected],
        assistant_target=target,
        direction_fragments=fragments,
        stocktake_model=_metadata(first, stocktake_route),
        deliberation_model=last_model,
        deliberation_models=fragment_models,
        dropped_candidate_ids=dropped,
        failure_raw_output=failure_raw,
        parse_error=error,
        input_hash=stable_hash(
            {
                "synthesis_version": MR_SYNTHESIS_VERSION,
                "problem": problem,
                "frontier": frontier_before,
                "search_context": search_context,
                "f1": _planning_safe_f1(f1),
                "f2": f2.to_dict(),
                "direction_plans": [
                    {
                        "candidate": row["candidate"].planning_dict(),
                        "disposition": row["disposition"],
                        "assessment": row["assessment"],
                    }
                    for row in plans
                ],
            }
        ),
    )


_TERMINATION_SCHEMA = {
    "type": "object",
    "properties": {
        "cot": {"type": "string"},
        "rationale": {"type": "string"},
    },
    "required": ["cot", "rationale"],
    "additionalProperties": False,
}


def _validate_termination_data(data: dict[str, Any]) -> None:
    cot = str(data.get("cot", ""))
    rationale = str(data.get("rationale", ""))
    if _PRIVILEGED_PROVENANCE_RE.search(cot) or _PRIVILEGED_PROVENANCE_RE.search(
        rationale
    ):
        raise ValueError("termination target mentions privileged pipeline provenance")
    # Non-emptiness alone is too weak: a literal "..." placeholder satisfies it
    # and assembles into a syntactically valid but contentless SFT target, which
    # is then indistinguishable from a real one downstream.  The MR stocktake
    # already enforces a floor; termination needs the same guard.
    if len(cot.split()) < 80:
        raise ValueError("termination CoT is too short to be a detailed stocktake")
    if len(rationale.split()) < 15:
        raise ValueError("termination rationale is too short to be a real explanation")
    assemble_termination_target(cot, rationale)


async def synthesize_termination_target(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    assessment: F5Record,
    route: str = "termination_cot",
    seed: int | None = None,
) -> TerminationTargetRecord:
    prompt = _render(
        load_prompt("termination_cot.txt"),
        problem=problem,
        frontier=frontier,
        termination_assessment=_prompt_json(assessment),
    )
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=_TERMINATION_SCHEMA,
        validator=_validate_termination_data,
    )
    parsed = getattr(result, "parsed", None) or {}
    cot = str(parsed.get("cot", "")).strip()
    rationale = str(parsed.get("rationale", "")).strip()
    error = getattr(result, "error", None)
    target = ""
    try:
        target = assemble_termination_target(cot, rationale)
    except ValueError as exc:
        error = error or str(exc)
    return TerminationTargetRecord(
        key=key,
        cot=cot,
        rationale=rationale,
        assistant_target=target,
        raw_output=_durable_text(result),
        model=_metadata(result, route),
        parse_error=error,
        input_hash=stable_hash(
            {
                "synthesis_version": TERMINATION_SYNTHESIS_VERSION,
                "problem": problem,
                "frontier": frontier,
                "assessment": assessment.to_dict(),
            }
        ),
    )


__all__ = [
    "MR_SYNTHESIS_VERSION",
    "TERMINATION_SYNTHESIS_VERSION",
    "synthesize_mr_target",
    "synthesize_termination_target",
]
