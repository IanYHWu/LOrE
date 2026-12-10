"""F1 visible-state assessment and direction generation."""

from pathlib import Path
from typing import Any

from ..schema import DirectionCandidate, F1Record, LayerAssessment, RecordKey
from ..structured import F1_RESPONSE_SCHEMA
from .f0 import _hash, _model, durable_text, parsed_mapping, render_template

PROMPT = Path(__file__).parents[1] / "prompts" / "f1_direction_generation.txt"
PROMPT_VERSION = "f1_direction_generation.v2"


def _validate_data(
    data: dict[str, Any], max_candidates: int
) -> tuple[LayerAssessment, list[DirectionCandidate]]:
    assessment = LayerAssessment.from_dict(data["assessment"])
    candidates = [DirectionCandidate.from_dict(x) for x in data.get("candidates", [])]
    if len(candidates) > max_candidates:
        raise ValueError("too many candidates")
    ids = [x.candidate_id for x in candidates]
    if any(not x for x in ids) or len(ids) != len(set(ids)):
        raise ValueError("candidate IDs must be unique")
    if any(not x.direction.strip() for x in candidates):
        raise ValueError("candidate direction is empty")
    return assessment, candidates


async def run_f1(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    route: str = "f1",
    max_candidates: int = 5,
    search_context: str = "",
    seed: int | None = None,
) -> F1Record:
    if not 1 <= max_candidates <= 5:
        raise ValueError("max_candidates must be between 1 and 5")
    prompt = render_template(
        PROMPT,
        problem=problem,
        frontier=frontier,
        max_candidates=max_candidates,
        search_context=search_context.strip()
        or "No additional search-budget guidance.",
    )
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        response_schema=F1_RESPONSE_SCHEMA,
        validator=lambda data: _validate_data(data, max_candidates),
    )
    raw = durable_text(result)
    error = getattr(result, "error", None)
    assessment = LayerAssessment()
    candidates = []
    try:
        data = parsed_mapping(result)
        assessment, candidates = _validate_data(data, max_candidates)
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary model parse failures
        error = error or str(exc)
        assessment = LayerAssessment()
        candidates = []
    return F1Record(
        key=key,
        problem=problem,
        frontier=frontier,
        assessment=assessment,
        candidates=candidates,
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "frontier": frontier,
                "search_context": search_context,
                "prompt": PROMPT_VERSION,
                "route": route,
            }
        ),
    )
