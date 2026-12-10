"""Single-branch Reasoning Cache inference algorithm.

The model-facing generator is deliberately injected.  The production CLI wraps
one shared :class:`inference.engine.AsyncVLLM`; tests can use a tiny fake without
importing vLLM on the login node.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import AsyncIterator, Callable, Protocol, Sequence

from inference.rc_rsa_utils import run_trajectories, stable_seed

from .prompts import PromptSet


class TextGenerator(Protocol):
    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str: ...


@dataclass(frozen=True)
class RCConfig:
    rounds: int = 4
    seed: int = 0
    summarize_final: bool = False
    # Emit every round's candidate in finals (budget curves): each round already
    # produces a complete answer, so "stop after round t" costs no extra call.
    every_round_finals: bool = False
    # A thinking summarizer: the cache is only ever the text after </think>,
    # never the thinking itself. A summary that never closes </think> is
    # resampled (fresh seed) up to summary_attempts times, then the trajectory
    # stops as invalid_summary.
    summary_require_think_close: bool = False
    summary_attempts: int = 1

    def __post_init__(self) -> None:
        if self.rounds <= 0:
            raise ValueError("RC rounds must be positive")
        if self.summary_attempts <= 0:
            raise ValueError("summary_attempts must be positive")


@dataclass
class RCStep:
    round_number: int
    cache_before: str
    reasoning_prompt: str
    reasoning_raw: str
    candidate_answer: str | None
    reasoning_wall_time_s: float
    summary_prompt: str | None = None
    summary_raw: str | None = None
    summary: str | None = None
    summary_wall_time_s: float | None = None
    cache_after: str = ""
    # Rejected summary attempts, oldest first; their tokens still count.
    summary_failed_raws: list[str] = field(default_factory=list)


@dataclass
class RCResult:
    problem_id: object
    sample_idx: int
    problem: str
    prompt_set: str
    termination_reason: str
    final_answer: str | None
    final_raw: str | None
    final_round: int | None
    rounds_completed: int
    wall_time_s: float
    steps: list[RCStep] = field(default_factory=list)
    every_round_finals: bool = False

    def to_dict(self) -> dict:
        finals = {}
        if self.every_round_finals:
            for step in self.steps:
                if step.candidate_answer is not None:
                    finals[str(step.round_number)] = {
                        "num_steps_used": step.round_number,
                        "final_raw": step.reasoning_raw,
                        "final_answer": step.candidate_answer,
                        "wall_time_s": None,
                    }
        if self.final_raw is not None and self.final_round is not None:
            finals[str(self.final_round)] = {
                "num_steps_used": self.final_round,
                "final_raw": self.final_raw,
                "final_answer": self.final_answer,
                "wall_time_s": self.wall_time_s,
            }
        return {
            "algorithm": "rc",
            "problem_id": self.problem_id,
            "sample_idx": self.sample_idx,
            "problem": self.problem,
            "prompt_set": self.prompt_set,
            "termination_reason": self.termination_reason,
            "rounds_completed": self.rounds_completed,
            "wall_time_s": self.wall_time_s,
            "final_answer": self.final_answer,
            "final_round": self.final_round,
            "finals": finals,
            "steps": [asdict(step) for step in self.steps],
        }


def extract_post_think(text: str) -> str | None:
    """Return a usable post-thinking answer, matching the training parser.

    Plain responses are accepted.  An explicitly opened but unclosed thinking
    block is rejected because it contains no reliable answer/cache boundary.
    """
    clean = (text or "").strip().removesuffix("<|im_end|>").rstrip()
    if not clean:
        return None
    lower = clean.lower()
    close = lower.rfind("</think>")
    if close >= 0:
        answer = clean[close + len("</think>") :].strip()
        return answer or None
    if "<think>" in lower:
        return None
    return clean


def extract_after_think_close(text: str) -> str | None:
    """Return only the text after </think>; None if thinking never closed."""
    clean = (text or "").strip().removesuffix("<|im_end|>").rstrip()
    close = clean.lower().rfind("</think>")
    if close < 0:
        return None
    return clean[close + len("</think>") :].strip() or None


async def run_problem(
    generator: TextGenerator,
    *,
    problem: str,
    problem_id: object,
    sample_idx: int,
    prompts: PromptSet,
    config: RCConfig,
) -> RCResult:
    started = time.perf_counter()
    cache = ""
    steps: list[RCStep] = []
    latest_answer: str | None = None
    latest_raw: str | None = None
    latest_round: int | None = None
    termination = "completed"

    for round_number in range(1, config.rounds + 1):
        reasoning_prompt = prompts.render_reasoning(
            problem=problem,
            cache=cache,
            round_number=round_number,
            total_rounds=config.rounds,
        )
        t0 = time.perf_counter()
        reasoning_raw = await generator.generate(
            reasoning_prompt,
            role="actor",
            seed=stable_seed(
                config.seed, problem_id, sample_idx, "rc", round_number, "actor"
            ),
        )
        reasoning_time = time.perf_counter() - t0
        answer = extract_post_think(reasoning_raw)
        step = RCStep(
            round_number=round_number,
            cache_before=cache,
            reasoning_prompt=reasoning_prompt,
            reasoning_raw=reasoning_raw,
            candidate_answer=answer,
            reasoning_wall_time_s=reasoning_time,
            cache_after=cache,
        )
        steps.append(step)
        if answer is None:
            termination = "invalid_reasoning"
            break

        latest_answer = answer
        latest_raw = reasoning_raw
        latest_round = round_number

        needs_summary = round_number < config.rounds or config.summarize_final
        if not needs_summary:
            continue
        summary_prompt = prompts.render_summary(
            problem=problem,
            cache=cache,
            reasoning=reasoning_raw,
            round_number=round_number,
            total_rounds=config.rounds,
        )
        extract = (extract_after_think_close if config.summary_require_think_close
                   else extract_post_think)
        t0 = time.perf_counter()
        for attempt in range(config.summary_attempts):
            # Attempt 0 keeps the historical seed.
            seed_parts = ("rc", round_number, "summary") + ((attempt,) if attempt else ())
            summary_raw = await generator.generate(
                summary_prompt,
                role="summarizer",
                seed=stable_seed(config.seed, problem_id, sample_idx, *seed_parts),
            )
            summary = extract(summary_raw)
            if summary is not None or attempt == config.summary_attempts - 1:
                break
            step.summary_failed_raws.append(summary_raw)
        summary_time = time.perf_counter() - t0
        step.summary_prompt = summary_prompt
        step.summary_raw = summary_raw
        step.summary = summary
        step.summary_wall_time_s = summary_time
        if summary is None:
            termination = "invalid_summary"
            break
        cache = summary
        step.cache_after = cache

    return RCResult(
        problem_id=problem_id,
        sample_idx=sample_idx,
        problem=problem,
        prompt_set=prompts.name,
        termination_reason=termination,
        final_answer=latest_answer,
        final_raw=latest_raw,
        final_round=latest_round,
        rounds_completed=len(steps),
        wall_time_s=time.perf_counter() - started,
        steps=steps,
        every_round_finals=config.every_round_finals,
    )


async def run_batch(
    generator: TextGenerator,
    problems: Sequence[dict | str],
    *,
    prompts: PromptSet,
    config: RCConfig,
    n_samples_per_problem: int = 1,
    max_trajectories: int | None = None,
    completed: set[tuple[object, int]] | None = None,
    on_progress: Callable[[int, int, RCResult], None] | None = None,
) -> AsyncIterator[RCResult]:
    async def one(problem: str, problem_id: object, sample_idx: int) -> RCResult:
        return await run_problem(
            generator,
            problem=problem,
            problem_id=problem_id,
            sample_idx=sample_idx,
            prompts=prompts,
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
    "RCConfig",
    "RCResult",
    "RCStep",
    "TextGenerator",
    "extract_after_think_close",
    "extract_post_think",
    "run_batch",
    "run_problem",
    "stable_seed",
]
