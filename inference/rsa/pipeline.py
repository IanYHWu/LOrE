"""Recursive Self-Aggregation inference algorithm."""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import AsyncIterator, Callable, Protocol, Sequence

from inference.rc_rsa_utils import run_trajectories, stable_seed

_AGGREGATION_TEMPLATE = (
    Path(__file__).with_name("prompts") / "rsa_aggregation.txt"
).read_text().strip()


class TextGenerator(Protocol):
    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str: ...

    async def count_tokens(self, text: str, *, role: str = "actor") -> int: ...


@dataclass(frozen=True)
class RSAConfig:
    population_size: int = 4
    subset_size: int = 2
    rounds: int = 8
    seed: int = 0
    parent_text: str = "full"
    final_aggregation: bool = False
    # Also aggregate every intermediate population into its own answer: the
    # "stop after round t" points of a budget curve. They feed nothing back.
    aggregate_every_round: bool = False
    allow_fewer_parents: bool = False
    public_parent_max_tokens: int | None = 16384

    def __post_init__(self) -> None:
        if self.population_size <= 0:
            raise ValueError("RSA population_size must be positive")
        if self.subset_size <= 0 or self.subset_size > self.population_size:
            raise ValueError("RSA subset_size must be in [1, population_size]")
        if self.rounds <= 0:
            raise ValueError("RSA rounds must be positive")
        if self.aggregate_every_round and not self.final_aggregation:
            raise ValueError("RSA aggregate_every_round requires final_aggregation")
        if self.parent_text not in {"full", "public"}:
            raise ValueError("RSA parent_text must be 'full' or 'public'")
        if (
            self.public_parent_max_tokens is not None
            and self.public_parent_max_tokens <= 0
        ):
            raise ValueError("RSA public_parent_max_tokens must be positive or None")


@dataclass
class RSACandidate:
    round_number: int
    slot: int
    parent_indices: list[int]
    prompt: str
    raw: str
    answer: str | None
    answer_tokens: int | None
    wall_time_s: float


@dataclass
class RSAResult:
    problem_id: object
    sample_idx: int
    problem: str
    parent_text: str
    public_parent_max_tokens: int | None
    allow_fewer_parents: bool
    final_aggregation_enabled: bool
    termination_reason: str
    rounds_completed: int
    selected_final_index: int | None
    final_answer: str | None
    final_raw: str | None
    wall_time_s: float
    populations: list[list[RSACandidate]] = field(default_factory=list)
    final_aggregation: RSACandidate | None = None
    # Aggregations of populations 1..T-1 (aggregate_every_round), None where a
    # round had no eligible candidate.
    round_aggregations: list[RSACandidate | None] = field(default_factory=list)

    def to_dict(self) -> dict:
        finals = {}
        # finals is keyed by sequential model calls: rounds plus one aggregation.
        for round_number, aggregation in enumerate(self.round_aggregations, 1):
            if aggregation is None:
                continue
            finals[str(round_number + 1)] = {
                "num_steps_used": round_number + 1,
                "final_raw": aggregation.raw,
                "final_answer": aggregation.answer,
                "selected_population_index": None,
                "final_aggregation": True,
                "termination_reason": (
                    "completed" if aggregation.answer is not None
                    else "no_final_answer"
                ),
                "wall_time_s": None,
            }
        final_step = self.rounds_completed + int(self.final_aggregation_enabled)
        # An early stop leaves a placeholder final, but never over a real
        # intermediate aggregation at the same step.
        if (
            self.final_raw is not None or self.final_aggregation_enabled
        ) and str(final_step) not in finals:
            finals[str(final_step)] = {
                "num_steps_used": final_step,
                "final_raw": self.final_raw or "",
                "final_answer": self.final_answer,
                "selected_population_index": self.selected_final_index,
                "final_aggregation": self.final_aggregation_enabled,
                "termination_reason": self.termination_reason,
                "wall_time_s": self.wall_time_s,
            }
        return {
            "algorithm": "rsa",
            "problem_id": self.problem_id,
            "sample_idx": self.sample_idx,
            "problem": self.problem,
            "parent_text": self.parent_text,
            "public_parent_max_tokens": self.public_parent_max_tokens,
            "allow_fewer_parents": self.allow_fewer_parents,
            "final_aggregation_enabled": self.final_aggregation_enabled,
            "termination_reason": self.termination_reason,
            "rounds_completed": self.rounds_completed,
            "selected_final_index": self.selected_final_index,
            "final_answer": self.final_answer,
            "wall_time_s": self.wall_time_s,
            "finals": finals,
            "populations": [
                [asdict(candidate) for candidate in population]
                for population in self.populations
            ],
            "final_aggregation": (
                asdict(self.final_aggregation)
                if self.final_aggregation is not None
                else None
            ),
            "round_aggregations": [
                asdict(aggregation) if aggregation is not None else None
                for aggregation in self.round_aggregations
            ],
        }


def normalize_candidate(text: str) -> str | None:
    candidate = (text or "").strip().removesuffix("<|im_end|>").rstrip()
    return candidate or None


def extract_public_answer(text: str) -> str | None:
    """Return text after a real closing think tag; fail closed otherwise.

    RSA public-parent mode needs an unambiguous reasoning/public boundary.
    Unlike the general RC answer parser, a completely tagless response is not
    treated as public text.
    """
    clean = normalize_candidate(text)
    if clean is None:
        return None
    close = clean.lower().rfind("</think>")
    if close < 0:
        return None
    answer = clean[close + len("</think>") :].strip()
    return answer or None


def parent_text(
    candidate: RSACandidate,
    mode: str,
    public_parent_max_tokens: int | None = None,
) -> str | None:
    """Return the candidate payload eligible for a later aggregation round."""
    if mode == "full":
        return candidate.raw or None
    if mode == "public":
        if public_parent_max_tokens is not None and (
            candidate.answer_tokens is None
            or candidate.answer_tokens > public_parent_max_tokens
        ):
            return None
        return candidate.answer or None
    raise ValueError(f"unknown RSA parent text mode: {mode!r}")


def sample_parent_indices(
    population_size: int,
    subset_size: int,
    *seed_parts: object,
) -> list[int]:
    if population_size <= 0:
        return []
    count = min(max(int(subset_size), 1), population_size)
    return random.Random(stable_seed(*seed_parts)).sample(range(population_size), count)


def render_aggregation_prompt(problem: str, candidates: Sequence[str]) -> str:
    if not candidates:
        raise ValueError("RSA aggregation requires at least one candidate")
    candidate_text = "\n\n".join(
        f"---- Solution {index} ----\n{candidate.strip()}"
        for index, candidate in enumerate(candidates, 1)
    )
    try:
        return _AGGREGATION_TEMPLATE.format(
            problem=problem,
            candidates=candidate_text,
            candidate_count=len(candidates),
        )
    except KeyError as exc:
        raise ValueError(f"unknown RSA prompt placeholder: {exc.args[0]}") from exc


async def run_problem(
    generator: TextGenerator,
    *,
    problem: str,
    problem_id: object,
    sample_idx: int,
    config: RSAConfig,
) -> RSAResult:
    started = time.perf_counter()
    populations: list[list[RSACandidate]] = []
    previous: list[RSACandidate] = []
    termination = "completed"

    async def make_candidate(
        *,
        round_number: int,
        slot: int,
        parent_indices: list[int],
        prompt: str,
        raw: str,
        elapsed: float,
    ) -> RSACandidate:
        normalized = normalize_candidate(raw) or ""
        answer = extract_public_answer(normalized)
        answer_tokens = None
        if answer is not None and config.parent_text == "public":
            answer_tokens = await generator.count_tokens(answer, role="actor")
        return RSACandidate(
            round_number=round_number,
            slot=slot,
            parent_indices=parent_indices,
            prompt=prompt,
            raw=normalized,
            answer=answer,
            answer_tokens=answer_tokens,
            wall_time_s=elapsed,
        )

    def eligible(population: list[RSACandidate]) -> list[tuple[int, str]]:
        return [
            (index, text)
            for index, candidate in enumerate(population)
            if (
                text := parent_text(
                    candidate,
                    config.parent_text,
                    config.public_parent_max_tokens,
                )
            ) is not None
        ]

    async def aggregate(
        pool: list[tuple[int, str]], round_number: int, seed_tag: tuple
    ) -> RSACandidate:
        prompt = render_aggregation_prompt(problem, [text for _index, text in pool])
        t0 = time.perf_counter()
        raw = await generator.generate(
            prompt,
            role="actor",
            seed=stable_seed(config.seed, problem_id, sample_idx, "rsa", *seed_tag),
        )
        return await make_candidate(
            round_number=round_number,
            slot=0,
            parent_indices=[index for index, _text in pool],
            prompt=prompt,
            raw=raw,
            elapsed=time.perf_counter() - t0,
        )

    # Intermediate aggregations run alongside the next round, not before it.
    round_tasks: list[asyncio.Task | None] = []

    try:
        for round_number in range(1, config.rounds + 1):
            parent_pool: list[tuple[int, str]] = []
            if round_number > 1:
                parent_pool = eligible(previous)
                if not parent_pool or (
                    len(parent_pool) < config.subset_size
                    and not config.allow_fewer_parents
                ):
                    termination = "insufficient_valid_parents"
                    break
                round_subset_size = min(config.subset_size, len(parent_pool))

            async def generate_slot(slot: int) -> RSACandidate:
                if round_number == 1:
                    parent_indices: list[int] = []
                    prompt = problem
                else:
                    parent_pool_indices = sample_parent_indices(
                        len(parent_pool),
                        round_subset_size,
                        config.seed,
                        problem_id,
                        sample_idx,
                        round_number,
                        slot,
                    )
                    selected_parents = [
                        parent_pool[index] for index in parent_pool_indices
                    ]
                    parent_indices = [index for index, _text in selected_parents]
                    prompt = render_aggregation_prompt(
                        problem,
                        [text for _index, text in selected_parents],
                    )
                t0 = time.perf_counter()
                raw = await generator.generate(
                    prompt,
                    role="actor",
                    seed=stable_seed(
                        config.seed,
                        problem_id,
                        sample_idx,
                        "rsa",
                        round_number,
                        slot,
                    ),
                )
                return await make_candidate(
                    round_number=round_number,
                    slot=slot,
                    parent_indices=parent_indices,
                    prompt=prompt,
                    raw=raw,
                    elapsed=time.perf_counter() - t0,
                )

            population = await asyncio.gather(
                *(generate_slot(slot) for slot in range(config.population_size))
            )
            populations.append(population)
            previous = population
            if config.aggregate_every_round and round_number < config.rounds:
                pool = eligible(population)
                round_tasks.append(
                    asyncio.ensure_future(aggregate(
                        pool, round_number + 1, ("round-aggregation", round_number)
                    ))
                    if pool
                    else None
                )

        selected = previous[0] if termination == "completed" and previous else None
        final_aggregation: RSACandidate | None = None
        if termination == "completed" and config.final_aggregation:
            final_parent_pool = eligible(previous)
            if not final_parent_pool:
                termination = "insufficient_final_candidates"
                selected = None
            else:
                final_aggregation = await aggregate(
                    final_parent_pool, config.rounds + 1, ("final-aggregation",)
                )
                selected = final_aggregation
        round_aggregations = [
            await task if task is not None else None for task in round_tasks
        ]
    except BaseException:
        for task in round_tasks:
            if task is not None and not task.done():
                task.cancel()
        raise
    if termination == "completed" and (
        selected is None or selected.answer is None
    ):
        termination = "no_final_answer"
    return RSAResult(
        problem_id=problem_id,
        sample_idx=sample_idx,
        problem=problem,
        parent_text=config.parent_text,
        public_parent_max_tokens=config.public_parent_max_tokens,
        allow_fewer_parents=config.allow_fewer_parents,
        final_aggregation_enabled=config.final_aggregation,
        termination_reason=termination,
        rounds_completed=len(populations),
        selected_final_index=(
            0 if selected is not None and final_aggregation is None else None
        ),
        final_answer=selected.answer if selected is not None else None,
        final_raw=selected.raw if selected is not None else None,
        wall_time_s=time.perf_counter() - started,
        populations=populations,
        final_aggregation=final_aggregation,
        round_aggregations=round_aggregations,
    )


async def run_batch(
    generator: TextGenerator,
    problems: Sequence[dict | str],
    *,
    config: RSAConfig,
    n_samples_per_problem: int = 1,
    max_trajectories: int | None = None,
    completed: set[tuple[object, int]] | None = None,
    on_progress: Callable[[int, int, RSAResult], None] | None = None,
) -> AsyncIterator[RSAResult]:
    async def one(problem: str, problem_id: object, sample_idx: int) -> RSAResult:
        return await run_problem(
            generator,
            problem=problem,
            problem_id=problem_id,
            sample_idx=sample_idx,
            config=config,
        )

    async for result in run_trajectories(
        problems,
        run_one=one,
        n_samples_per_problem=n_samples_per_problem,
        max_trajectories=max_trajectories,
        completed=completed,
        on_progress=on_progress,
    ):
        yield result


__all__ = [
    "RSACandidate",
    "RSAConfig",
    "RSAResult",
    "TextGenerator",
    "extract_public_answer",
    "normalize_candidate",
    "parent_text",
    "render_aggregation_prompt",
    "run_batch",
    "run_problem",
    "sample_parent_indices",
    "stable_seed",
]
