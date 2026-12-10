"""Dependency-light helpers shared by the RC and RSA algorithms."""
from __future__ import annotations

import asyncio
import hashlib
from typing import AsyncIterator, Awaitable, Callable, Sequence, TypeVar


ResultT = TypeVar("ResultT")


def stable_seed(*parts: object) -> int:
    """Derive a deterministic 32-bit seed from a structured identity."""
    payload = "\x00".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def problem_fields(item: dict | str, index: int) -> tuple[str, object]:
    """Normalize one input row while preserving its stable problem id."""
    if isinstance(item, str):
        if not item.strip():
            raise ValueError(f"problem at input index {index} is empty")
        return item, index
    problem = item.get("problem")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(f"problem at input index {index} is missing non-empty 'problem'")
    for key in ("id", "row_id", "problem_id"):
        if item.get(key) is not None:
            return problem, item[key]
    return problem, index


async def run_trajectories(
    problems: Sequence[dict | str],
    *,
    run_one: Callable[[str, object, int], Awaitable[ResultT]],
    n_samples_per_problem: int = 1,
    max_trajectories: int | None = None,
    completed: set[tuple[object, int]] | None = None,
    on_progress: Callable[[int, int, ResultT], None] | None = None,
) -> AsyncIterator[ResultT]:
    """Run independent problem trajectories concurrently and yield on completion."""
    if n_samples_per_problem <= 0:
        raise ValueError("n_samples_per_problem must be positive")
    if max_trajectories is not None and max_trajectories <= 0:
        raise ValueError("max_trajectories must be positive or None")
    semaphore = asyncio.Semaphore(max_trajectories) if max_trajectories else None

    async def bounded(problem: str, problem_id: object, sample_idx: int) -> ResultT:
        if semaphore is None:
            return await run_one(problem, problem_id, sample_idx)
        async with semaphore:
            return await run_one(problem, problem_id, sample_idx)

    tasks = []
    for index, item in enumerate(problems):
        problem, problem_id = problem_fields(item, index)
        for sample_idx in range(n_samples_per_problem):
            if completed and (problem_id, sample_idx) in completed:
                continue
            tasks.append(
                asyncio.create_task(bounded(problem, problem_id, sample_idx))
            )

    done = 0
    try:
        for future in asyncio.as_completed(tasks):
            result = await future
            done += 1
            if on_progress is not None:
                on_progress(done, len(tasks), result)
            yield result
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


__all__ = ["problem_fields", "run_trajectories", "stable_seed"]
