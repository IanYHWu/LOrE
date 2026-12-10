"""Final-answer generation and rubric-aware judging for completed collection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..rendering import post_think
from ..schema import FinalAnswerJudgeRecord, FinalAnswerRecord, RecordKey
from .f0 import _hash, _model, durable_text, render_template

ANSWER_PROMPT = Path(__file__).parents[1] / "prompts" / "final_answer.txt"
JUDGE_PROMPT = Path(__file__).parents[1] / "prompts" / "final_answer_judge.txt"
ANSWER_PROMPT_VERSION = "final_answer.v1"
JUDGE_PROMPT_VERSION = "final_answer_judge.v1"
_REFERENCE_LEAK = re.compile(
    r"\b(?:the visible frontier|the exploration record|the provided frontier|"
    r"exploration\s+\d+[a-z]?)\b",
    re.IGNORECASE,
)
_FINAL_SCORE_RE = re.compile(
    r"<final_score>(.*?)</final_score>", re.IGNORECASE | re.DOTALL
)
_MAX_SCORE_RE = re.compile(r"<max_score>(.*?)</max_score>", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def _render(path: Path, **values: str) -> str:
    prompt = render_template(path, **values)
    for name, value in values.items():
        prompt = prompt.replace(f"<<{name}>>", value)
    return prompt


def _parse_judge_text(text: str) -> tuple[float, float, str]:
    """Parse the same first-tag score contract used by the RL judge."""

    public_text = post_think(text)
    score_blocks = _FINAL_SCORE_RE.findall(public_text)
    max_blocks = _MAX_SCORE_RE.findall(public_text)
    if not score_blocks or not max_blocks:
        raise ValueError("judge omitted final_score or max_score tags")
    score_match = _NUMBER_RE.search(score_blocks[0])
    max_match = _NUMBER_RE.search(max_blocks[0])
    if not score_match or not max_match:
        raise ValueError("judge score tags do not contain numbers")
    score = float(score_match.group())
    maximum = float(max_match.group())
    if maximum <= 0:
        raise ValueError("judge max_score must be positive")
    explanation = _FINAL_SCORE_RE.sub("", _MAX_SCORE_RE.sub("", public_text)).strip()
    return score, maximum, explanation


def _validate_judge_text(text: str) -> None:
    _parse_judge_text(text)


def _validate_answer_text(raw: str) -> None:
    answer = post_think(raw).strip()
    if not answer:
        raise ValueError("empty final answer")
    if re.search(r"<\s*/?\s*think\b", answer, re.IGNORECASE):
        raise ValueError("final answer contains an unfinished reasoning boundary")
    if _REFERENCE_LEAK.search(answer):
        raise ValueError("final answer leaks the hidden exploration framing")


async def generate_final_answer(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    frontier: str,
    terminated: bool,
    route: str = "final_answer",
    seed: int | None = None,
) -> FinalAnswerRecord:
    """Generate one answer from the latest visible frontier.

    This runs for both terminated and incomplete trajectories.  Rubric/F0 data
    is deliberately absent from the writer call.
    """

    prompt = _render(ANSWER_PROMPT, problem=problem.strip(), frontier=frontier.strip())
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        text_validator=_validate_answer_text,
    )
    raw = durable_text(result)
    answer = post_think(raw).strip()
    error = getattr(result, "error", None)
    try:
        _validate_answer_text(raw)
    except ValueError as exc:
        error = error or str(exc)
    return FinalAnswerRecord(
        key=key,
        problem=problem,
        frontier=frontier,
        answer=answer,
        terminated=terminated,
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "frontier": frontier,
                "terminated": terminated,
                "prompt": ANSWER_PROMPT_VERSION,
                "route": route,
            }
        ),
    )


async def judge_final_answer(
    router: Any,
    *,
    key: RecordKey,
    problem: str,
    rubric: str,
    answer: FinalAnswerRecord | str,
    reference_solution: str = "",
    route: str = "final_judge",
    seed: int | None = None,
) -> FinalAnswerJudgeRecord:
    """Judge an answer on its rubric scale and validate the returned score."""

    answer_text = answer.answer if isinstance(answer, FinalAnswerRecord) else answer
    prompt = _render(
        JUDGE_PROMPT,
        question=problem.strip(),
        rubric=rubric.strip(),
        answer=reference_solution.strip() or "(none provided)",
        student_answer=answer_text.strip(),
    )
    result = await router.generate(
        route,
        [{"role": "user", "content": prompt}],
        seed=seed,
        text_validator=_validate_judge_text,
    )
    raw = durable_text(result)
    error = getattr(result, "error", None)
    score: float | None = None
    score_scale = ""
    explanation = ""
    try:
        score, maximum, explanation = _parse_judge_text(raw)
        score_scale = f"0-{maximum:g}"
    except Exception as exc:  # noqa: BLE001 - preserve arbitrary judge parse failures
        error = error or str(exc)
        score = None

    return FinalAnswerJudgeRecord(
        key=key,
        score=score,
        score_scale=score_scale,
        explanation=explanation,
        raw_output=raw,
        model=_model(result, route, seed),
        parse_error=error,
        input_hash=_hash(
            {
                "problem": problem,
                "rubric": rubric,
                "answer": answer_text,
                "reference_solution": reference_solution,
                "prompt": JUDGE_PROMPT_VERSION,
                "route": route,
            }
        ),
    )


def normalized_score(record: FinalAnswerJudgeRecord) -> float | None:
    """Return a normalized score from canonical ``0-M`` score-scale text."""

    if record.score is None:
        return None
    try:
        maximum = float(record.score_scale.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return None
    return max(0.0, min(record.score / maximum, 1.0)) if maximum > 0 else None


run_final_answer = generate_final_answer
run_final_answer_judge = judge_final_answer


__all__ = [
    "generate_final_answer",
    "judge_final_answer",
    "normalized_score",
    "run_final_answer",
    "run_final_answer_judge",
]
