"""Guided fallback: translate one privileged gap into one natural direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..schema import (
    CandidateType,
    DirectionCandidate,
    F0Record,
    F5Record,
    GuidedDirectionRecord,
    RecordKey,
    TerminationDecision,
)
from ..structured import GUIDED_RESPONSE_SCHEMA
from .f0 import _hash, _model, durable_text, parsed_mapping, render_template

PROMPT = Path(__file__).parents[1] / "prompts" / "guided_direction.txt"
PROMPT_VERSION = "guided_direction.v2"


def _natural_candidate_id(key: RecordKey) -> str:
    """Create an opaque ID that does not disclose guided provenance."""

    return f"c-{_hash(key.as_tuple())[:10]}"


def _find_item(f0: F0Record, item_id: str) -> Any:
    for item in f0.checklist:
        if item.item_id == item_id:
            return item
    raise ValueError(f"F5 selected unknown guided checklist item {item_id!r}")


def _item_prompt_view(item: Any) -> dict[str, Any]:
    """Expose the selected obligation without JsonRecord storage fields."""

    return {
        "item_id": item.item_id,
        "obligation": item.obligation,
        "importance": item.importance,
        "acceptable_evidence": list(item.acceptable_evidence),
        "verification_needed": bool(item.verification_needed),
    }


def _validate_data(data: dict[str, Any]) -> None:
    direction = str(data.get("direction", "")).strip()
    if not direction:
        raise ValueError("guided direction is empty")
    if "<direction" in direction.lower() or "<terminate" in direction.lower():
        raise ValueError("guided direction contains a control tag")
    CandidateType(str(data.get("candidate_type", data.get("type", "develop"))).lower())


async def generate_guided_direction(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    f0: F0Record,
    termination: F5Record,
    retry_feedback: str = "",
    route: str = "guided",
    seed: int | None = None,
) -> GuidedDirectionRecord:
    """Create exactly one guided candidate without exposing F0 to execution.

    The ordinary F1 candidates for this layer must be generated in a separate
    call that never receives ``f0`` or ``termination``.
    """

    if termination.decision is not TerminationDecision.CONTINUE:
        raise ValueError("guided generation is invalid after a terminate decision")
    if not termination.guided_item_id:
        raise ValueError("guided generation requires an F5 guided_item_id")
    item = _find_item(f0, termination.guided_item_id)
    item_view = _item_prompt_view(item)
    obligation = json.dumps(item_view, ensure_ascii=False, indent=2)
    diagnostic = termination.guided_diagnostic or termination.reason
    # F5 must nominate an item whenever it continues, including when every
    # obligation is already `present` and what is actually missing is a
    # later-layer independent check. Without the status the generator reads
    # every nomination as a gap to close, proposes work the frontier already
    # contains, and F2 rightly rejects it as redundant until the rescue budget
    # runs out.
    status = next(
        (
            str(getattr(row.status, "value", row.status) or "")
            for row in termination.checklist
            if row.item_id == termination.guided_item_id
        ),
        "",
    )
    retry_context = (
        retry_feedback.strip() or "(none — this is the first rescue attempt)"
    )
    prompt = render_template(
        PROMPT,
        problem=problem.strip(),
        frontier=frontier.strip(),
        obligation=obligation,
        diagnostic=diagnostic,
        status=status or "unknown",
        retry_feedback=retry_context,
    )
    # This prompt uses <<name>> markers so it cannot accidentally collide with
    # mathematical braces.  Support the shared renderer's {name} form too.
    for name, value in {
        "problem": problem.strip(),
        "frontier": frontier.strip(),
        "obligation": obligation,
        "diagnostic": diagnostic,
        "status": status or "unknown",
        "retry_feedback": retry_context,
    }.items():
        prompt = prompt.replace(f"<<{name}>>", value)

    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=GUIDED_RESPONSE_SCHEMA,
        validator=_validate_data,
    )
    raw = durable_text(result)
    error = getattr(result, "error", None)
    candidate_id = _natural_candidate_id(key)
    candidate = DirectionCandidate(
        candidate_id=candidate_id,
        direction="",
        candidate_type=CandidateType.DEVELOP,
        target=item.obligation,
        why_valuable="",
        guided=True,
        source_item_id=item.item_id,
    )
    try:
        data = parsed_mapping(result)
        _validate_data(data)
        direction = str(data.get("direction", "")).strip()
        candidate = DirectionCandidate(
            candidate_id=candidate_id,
            direction=direction,
            candidate_type=CandidateType(
                str(data.get("candidate_type", data.get("type", "develop"))).lower()
            ),
            target=str(data.get("target", item.obligation)),
            why_valuable=str(data.get("rationale", data.get("why_valuable", ""))),
            guided=True,
            source_item_id=item.item_id,
        )
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        error = error or str(exc)

    return GuidedDirectionRecord(
        key=key,
        item_id=item.item_id,
        diagnostic=diagnostic,
        candidate=candidate,
        retry_feedback=retry_feedback.strip(),
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "frontier": frontier,
                "item": item_view,
                "diagnostic": diagnostic,
                "retry_feedback": retry_feedback.strip(),
                "prompt": PROMPT_VERSION,
                "route": route,
            }
        ),
    )


run_guided = generate_guided_direction


__all__ = ["generate_guided_direction", "run_guided"]
