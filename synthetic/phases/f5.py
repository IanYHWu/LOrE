"""F5: privileged checklist-based termination assessment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from ..rendering import load_prompt
from ..schema import (
    ChecklistAssessment,
    ChecklistStatus,
    F5Record,
    RecordKey,
    TerminationDecision,
)
from ..structured import F5_RESPONSE_SCHEMA
from .f0 import _hash, _model, durable_text, parsed_mapping

PROMPT_VERSION = "f5_termination.v2"
CHECKLIST_STATUSES = {"present", "partial", "missing", "not_applicable"}
DECISIONS = {"terminate", "continue"}

# A rubric encodes one solution route, and F0 is told not to reject a problem
# merely because of that.  When the investigation solves the problem by another
# route, every obligation describing the rubric's route is genuinely moot, and
# the auditor has no way to say "solved, differently" other than
# `not_applicable`.  Requiring `present` there deadlocked those trajectories:
# the audit was right, the decision was right, and the run died anyway.
#
# So `not_applicable` satisfies a required obligation for the purposes of
# stopping.  It is the weaker claim of the two, and the risk is that it becomes
# a dumping ground for real gaps, so the prompt defines it narrowly and
# `not_applicable_required_ids` records every use for downstream filtering.
SATISFIED_STATUSES = {"present", "not_applicable"}


@dataclass(frozen=True)
class _CoveragePayload:
    item_id: str
    status: str
    supporting_exploration_ids: list[str]
    adequately_verified: bool
    explanation: str


@dataclass(frozen=True)
class _TerminationPayload:
    checklist: list[_CoveragePayload]
    major_unverified_claims: list[str]
    decision: str
    reason: str
    priority_item_id: str | None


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


def _f0_prompt_view(f0: Any) -> dict[str, Any]:
    """Return only semantic teacher data, never persisted F0 bookkeeping."""

    checklist = _value(f0, "checklist", _value(f0, "checklist_items", ()))
    validity = _value(f0, "validity", "")
    validity = getattr(validity, "value", validity)
    return {
        "validity": str(validity),
        "validity_issues": list(_value(f0, "validity_issues", ())),
        "checklist": [
            {
                "item_id": str(_value(item, "item_id", _value(item, "id", ""))),
                "obligation": str(_value(item, "obligation", "")),
                "importance": str(_value(item, "importance", "required")),
                "acceptable_evidence": list(_value(item, "acceptable_evidence", ())),
                "verification_needed": bool(_value(item, "verification_needed", False)),
            }
            for item in checklist
        ],
    }


def _coerce_payload(parsed: Any) -> _TerminationPayload:
    if isinstance(parsed, _TerminationPayload):
        return parsed
    data = asdict(parsed) if is_dataclass(parsed) else parsed
    if not isinstance(data, Mapping):
        raise TypeError("F5 did not return a structured assessment")
    coverage = [
        item if isinstance(item, _CoveragePayload) else _CoveragePayload(**dict(item))
        for item in data.get("checklist", [])
    ]
    return _TerminationPayload(
        checklist=coverage,
        major_unverified_claims=list(data.get("major_unverified_claims", [])),
        decision=str(data.get("decision", "")),
        reason=str(data.get("reason", "")),
        priority_item_id=data.get("priority_item_id"),
    )


def _f0_item_ids(f0: Any) -> tuple[str, ...]:
    checklist = _value(f0, "checklist", _value(f0, "checklist_items", ()))
    return tuple(
        str(_value(item, "item_id", _value(item, "id", ""))) for item in checklist
    )


def _verification_item_ids(f0: Any) -> set[str]:
    checklist = _value(f0, "checklist", _value(f0, "checklist_items", ()))
    return {
        str(_value(item, "item_id", _value(item, "id", "")))
        for item in checklist
        if bool(_value(item, "verification_needed", False))
    }


def _required_item_ids(f0: Any) -> set[str]:
    checklist = _value(f0, "checklist", _value(f0, "checklist_items", ()))
    return {
        str(_value(item, "item_id", _value(item, "id", "")))
        for item in checklist
        if str(_value(item, "importance", "required")).lower() == "required"
    }


def _validate_payload(payload: _TerminationPayload, f0: Any) -> None:
    if payload.decision not in DECISIONS:
        raise ValueError(f"invalid F5 decision: {payload.decision}")
    ids = [item.item_id for item in payload.checklist]
    expected = _f0_item_ids(f0)
    if len(ids) != len(set(ids)):
        raise ValueError("F5 returned duplicate checklist item IDs")
    if expected and set(ids) != set(expected):
        raise ValueError(f"F5 checklist mismatch: expected {expected}, got {ids}")
    for item in payload.checklist:
        if item.status not in CHECKLIST_STATUSES:
            raise ValueError(f"invalid checklist status: {item.status}")
    verification_items = _verification_item_ids(f0)
    required_items = _required_item_ids(f0)
    if payload.decision == "terminate":
        if payload.priority_item_id is not None:
            raise ValueError("terminating F5 result cannot select a missing item")
        if any(
            (item.item_id in required_items and item.status not in SATISFIED_STATUSES)
            or (
                item.item_id in verification_items
                and item.status == "present"
                and not item.adequately_verified
            )
            for item in payload.checklist
        ):
            raise ValueError("F5 cannot terminate with unmet checklist obligations")
        if payload.major_unverified_claims:
            raise ValueError("F5 cannot terminate with major unverified claims")
    else:
        eligible = {
            item.item_id
            for item in payload.checklist
            if (item.item_id in required_items and item.status != "present")
            or (
                item.item_id in verification_items
                and item.status == "present"
                and not item.adequately_verified
            )
        }
        if not payload.priority_item_id:
            raise ValueError(
                "continuing F5 result must select a priority checklist item"
            )
        # A new load-bearing claim can arise inside an otherwise complete
        # alternative proof even when F0 did not pre-mark that exact
        # verification need.  In that case the model points to the checklist
        # obligation whose apparent satisfaction depends on the claim.
        major_claim_priority = bool(
            payload.major_unverified_claims
        ) and payload.priority_item_id in set(expected)
        if payload.priority_item_id not in eligible and not major_claim_priority:
            raise ValueError(
                "continuing F5 result must prioritize an unmet checklist item "
                "or an item affected by a major unverified claim"
            )


async def assess_termination(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    f0: Any,
    frontier: str,
    route: str = "f5",
    confirmation_route: str | None = None,
    prompt_version: str = PROMPT_VERSION,
    seed: int | None = None,
) -> F5Record:
    """Assess readiness and optionally confirm a proposed stop once.

    The structured record is teacher-only until guided mode begins.  The
    collector may separately derive a rubric-free search-budget instruction
    from an early stop, but never exposes this checklist or its diagnostics to
    ordinary F1/F2.
    """

    template = load_prompt("f5_termination.txt")
    prompt = _render(
        template,
        problem=problem.strip(),
        f0=_json(_f0_prompt_view(f0)),
        frontier=frontier.strip(),
    )
    first = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=F5_RESPONSE_SCHEMA,
        validator=lambda data: _validate_payload(_coerce_payload(data), f0),
    )
    raw_first = durable_text(first)
    error = getattr(first, "error", None)
    try:
        first_payload = _coerce_payload(parsed_mapping(first))
        _validate_payload(first_payload, f0)
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        return F5Record(
            key=key,
            checklist=[],
            major_unverified_claims=[],
            decision=TerminationDecision.CONTINUE,
            reason="Termination assessment could not be parsed safely.",
            raw_output=raw_first,
            initial_raw_output=raw_first,
            model=_model(first, route, seed),
            parse_error=error or str(exc),
            input_hash=_hash(
                {
                    "problem": problem,
                    "f0": f0.to_dict() if hasattr(f0, "to_dict") else f0,
                    "frontier": frontier,
                    "prompt": prompt_version,
                    "route": route,
                }
            ),
        )

    payload = first_payload
    chosen = first
    if first_payload.decision == "terminate" and confirmation_route:
        confirm_prompt = (
            prompt + "\n\nA first-pass reviewer proposed termination. Independently "
            "confirm or reject that stop; do not defer merely to the prior "
            "review. Do not confirm unless the frontier identifies a distinct "
            "exploration from a later frontier layer that independently checked "
            "a major claim after the claim was established. Its assessment was:\n"
            + _json(asdict(first_payload))
        )
        second = await router.generate(
            confirmation_route,
            [{"role": "user", "content": confirm_prompt}],
            seed=None if seed is None else seed + 1,
            response_schema=F5_RESPONSE_SCHEMA,
            validator=lambda data: _validate_payload(_coerce_payload(data), f0),
        )
        try:
            payload = _coerce_payload(parsed_mapping(second))
            _validate_payload(payload, f0)
        except Exception as exc:  # noqa: BLE001 - preserve confirmation parse failures
            return F5Record(
                key=key,
                checklist=[],
                major_unverified_claims=[],
                decision=TerminationDecision.CONTINUE,
                reason="Termination confirmation could not be parsed safely.",
                raw_output=durable_text(second),
                initial_raw_output=raw_first,
                confirmation_used=True,
                model=_model(
                    second, confirmation_route, None if seed is None else seed + 1
                ),
                parse_error=getattr(second, "error", None) or str(exc),
                input_hash=_hash(
                    {
                        "problem": problem,
                        "f0": f0.to_dict() if hasattr(f0, "to_dict") else f0,
                        "frontier": frontier,
                        "prompt": prompt_version,
                        "route": route,
                        "confirmation_route": confirmation_route,
                    }
                ),
            )
        chosen = second

    coverages = [
        ChecklistAssessment(
            item_id=item.item_id,
            status=ChecklistStatus(item.status),
            supporting_explorations=list(item.supporting_exploration_ids),
            verification="adequate" if item.adequately_verified else "insufficient",
            explanation=item.explanation,
        )
        for item in payload.checklist
    ]
    input_hash = _hash(
        {
            "problem": problem,
            "f0": f0.to_dict() if hasattr(f0, "to_dict") else f0,
            "frontier": frontier,
            "prompt_version": prompt_version,
            "route": route,
            "confirmation_route": confirmation_route,
            "seed": seed,
        }
    )
    guided_diagnostic = ""
    if payload.priority_item_id:
        guided_diagnostic = next(
            (
                item.explanation
                for item in payload.checklist
                if item.item_id == payload.priority_item_id
            ),
            payload.reason,
        )
    chosen_route = (
        confirmation_route
        if first_payload.decision == "terminate" and confirmation_route
        else route
    )
    chosen_seed = (None if seed is None else seed + 1) if chosen is not first else seed
    not_applicable_required = [
        item.item_id
        for item in payload.checklist
        if item.item_id in _required_item_ids(f0) and item.status == "not_applicable"
    ]
    return F5Record(
        key=key,
        checklist=coverages,
        major_unverified_claims=list(payload.major_unverified_claims),
        decision=TerminationDecision(payload.decision),
        reason=payload.reason,
        guided_item_id=payload.priority_item_id,
        guided_diagnostic=guided_diagnostic,
        not_applicable_required_ids=not_applicable_required,
        raw_output=getattr(chosen, "text", "") or "",
        initial_raw_output=raw_first,
        confirmation_used=chosen is not first,
        model=_model(chosen, chosen_route, chosen_seed),
        parse_error=getattr(chosen, "error", None),
        input_hash=input_hash,
    )


run_f5 = assess_termination


__all__ = ["assess_termination", "run_f5"]
