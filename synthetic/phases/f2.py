"""F2 joint pre-execution direction assessment."""

import json
from pathlib import Path
from typing import Any

from ..schema import CandidateAssessment, F1Record, F2Record, PassFail, RecordKey
from ..structured import F2_RESPONSE_SCHEMA
from .f0 import _hash, _model, durable_text, parsed_mapping, render_template

PROMPT = Path(__file__).parents[1] / "prompts" / "f2_direction_assessment.txt"
PROMPT_VERSION = "f2_direction_assessment.v2"


def _validate_data(
    data: dict[str, Any], expected: set[str], max_selected: int
) -> list[CandidateAssessment]:
    rows = [CandidateAssessment.from_dict(x) for x in data.get("assessments", [])]
    actual = [x.candidate_id for x in rows]
    if set(actual) != expected or len(actual) != len(set(actual)):
        raise ValueError("must assess every candidate exactly once")
    if sorted(x.rank for x in rows) != list(range(1, len(rows) + 1)):
        raise ValueError("ranks must be consecutive")
    passed = [x.rank for x in rows if x.decision is PassFail.PASS]
    failed = [x.rank for x in rows if x.decision is PassFail.FAIL]
    if passed and failed and max(passed) > min(failed):
        raise ValueError("passing directions must rank ahead of failures")
    if len(passed) > max_selected:
        raise ValueError("F2 passed more directions than can be executed")
    return rows


async def run_f2(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    direction_generation: F1Record,
    route: str = "f2",
    max_selected: int = 3,
    search_context: str = "",
    seed: int | None = None,
) -> F2Record:
    payload = {
        "assessment": direction_generation.assessment.to_dict(),
        "candidates": [x.planning_dict() for x in direction_generation.candidates],
    }
    prompt = render_template(
        PROMPT,
        problem=problem,
        frontier=frontier,
        max_selected=max_selected,
        search_context=search_context.strip()
        or "No additional search-budget guidance.",
        direction_generation=json.dumps(payload, ensure_ascii=False, indent=2),
    )
    expected = {x.candidate_id for x in direction_generation.candidates}
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=F2_RESPONSE_SCHEMA,
        validator=lambda data: _validate_data(data, expected, max_selected),
    )
    raw = durable_text(result)
    error = getattr(result, "error", None)
    rows = []
    try:
        data = parsed_mapping(result)
        rows = _validate_data(data, expected, max_selected)
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        error = error or str(exc)
        rows = []
    return F2Record(
        key=key,
        assessments=rows,
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "frontier": frontier,
                "f1": payload,
                "search_context": search_context,
                "prompt": PROMPT_VERSION,
                "route": route,
            }
        ),
    )


def selected_candidate_ids(record: F2Record, *, limit: int = 3) -> list[str]:
    return record.passing_ids(limit)
