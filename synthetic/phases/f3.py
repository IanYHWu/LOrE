"""F3: concurrent, independent execution of selected directions."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..rendering import load_prompt, post_think
from ..schema import ExecutionRecord, RecordKey
from .f0 import _hash, _model, durable_text

PROMPT_VERSION = "f3_execute.v1"


def _validate_execution_text(raw: str) -> None:
    if "</think>" not in raw:
        raise ValueError("missing completed </think>")
    if not post_think(raw).strip():
        raise ValueError("empty post-thinking execution")


@dataclass(frozen=True)
class ExecutionRequest:
    """One independently executable direction selected by F2."""

    key: RecordKey
    candidate_id: str
    direction: str
    seed: int | None = None
    guided: bool = False
    attempt: int = 0


def _render(template: str, **values: str) -> str:
    for name, value in values.items():
        template = template.replace(f"<<{name}>>", value)
    return template


async def execute_directions(
    router: Any,
    *,
    requests: Sequence[ExecutionRequest],
    problem: str,
    frontier: str,
    route: str = "f3",
    prompt_version: str = PROMPT_VERSION,
) -> tuple[ExecutionRecord, ...]:
    """Execute at most three directions concurrently with isolated prompts.

    Each call receives exactly one direction.  Sibling directions, F0, F2
    scores, and guided provenance are deliberately absent from model input.
    Output ordering is deterministic and matches ``requests`` even though the
    backend calls run concurrently.
    """

    if not requests:
        return ()
    if len(requests) > 3:
        raise ValueError("F3 executes at most three directions per layer")
    if any(not request.direction.strip() for request in requests):
        raise ValueError("F3 directions must be non-empty")

    template = load_prompt("f3_execute.txt")

    async def run_one(request: ExecutionRequest) -> ExecutionRecord:
        prompt = _render(
            template,
            problem=problem.strip(),
            frontier=frontier.strip(),
            direction=request.direction.strip(),
        )
        result = await router.generate(
            route,
            [{"role": "user", "content": prompt}],
            seed=request.seed,
            text_validator=_validate_execution_text,
        )
        raw = durable_text(result)
        completed_think = "</think>" in raw
        durable = post_think(raw) if completed_think else ""
        error = getattr(result, "error", None)
        ok = bool(getattr(result, "ok", error is None))
        usable = bool(ok and completed_think and durable.strip())
        if ok and not completed_think:
            error = "missing completed </think>"
        elif ok and not durable.strip():
            error = "empty post-thinking execution"

        input_hash = _hash(
            {
                "problem": problem,
                "frontier": frontier,
                "direction": request.direction,
                "prompt_version": prompt_version,
                "route": route,
            }
        )
        return ExecutionRecord(
            key=request.key,
            candidate_id=request.candidate_id,
            direction=request.direction.strip(),
            frontier=frontier,
            raw_output=raw,
            report=durable.strip(),
            guided=request.guided,
            attempt=request.attempt,
            model=_model(result, route, request.seed),
            parse_error=None if usable else (error or "unusable execution"),
            input_hash=input_hash,
        )

    return tuple(await asyncio.gather(*(run_one(request) for request in requests)))


run_f3 = execute_directions


__all__ = ["ExecutionRequest", "execute_directions", "run_f3"]
