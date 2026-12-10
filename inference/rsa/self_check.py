"""Dependency-free launch checks for the RSA inference path."""
from __future__ import annotations

import asyncio

from .pipeline import RSAConfig, run_problem


class _Generator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate(self, user_prompt: str, *, role: str, seed: int) -> str:
        assert role == "actor"
        self.calls.append(user_prompt)
        return f"<think>private-{seed}</think>\npublic-{seed}"

    async def count_tokens(self, text: str, *, role: str = "actor") -> int:
        assert role == "actor"
        return len(text.split())


async def _check() -> None:
    generator = _Generator()
    result = await run_problem(
        generator,
        problem="Solve the test problem.",
        problem_id="self-check",
        sample_idx=0,
        config=RSAConfig(
            population_size=4,
            subset_size=2,
            rounds=2,
            seed=7,
            parent_text="public",
            final_aggregation=True,
        ),
    )
    assert result.termination_reason == "completed"
    assert result.rounds_completed == 2
    assert result.final_aggregation is not None
    assert result.final_aggregation.parent_indices == [0, 1, 2, 3]
    assert len(generator.calls) == 9
    assert all("private-" not in prompt for prompt in generator.calls[4:])
    record = result.to_dict()
    assert record["parent_text"] == "public"
    assert record["final_aggregation_enabled"] is True
    assert record["finals"]["3"]["final_aggregation"] is True


def main() -> None:
    asyncio.run(_check())
    print("RSA endpoint self-check passed", flush=True)


if __name__ == "__main__":
    main()
