"""Prompt loading and strict rendering for RC inference."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


_PROMPT_DIR = Path(__file__).with_name("prompts")


@dataclass(frozen=True)
class PromptSet:
    name: str
    reasoning: str
    summarization: str
    empty_reasoning_cache: str
    empty_summary_cache: str

    def render_reasoning(
        self,
        *,
        problem: str,
        cache: str,
        round_number: int,
        total_rounds: int,
    ) -> str:
        return _render(
            self.reasoning,
            problem=problem,
            curr_summary=cache or self.empty_reasoning_cache,
            round_number=round_number,
            total_rounds=total_rounds,
        )

    def render_summary(
        self,
        *,
        problem: str,
        cache: str,
        reasoning: str,
        round_number: int,
        total_rounds: int,
    ) -> str:
        return _render(
            self.summarization,
            problem=problem,
            existing_summary=cache or self.empty_summary_cache,
            reasoning=reasoning,
            round_number=round_number,
            total_rounds=total_rounds,
        )


def _read(name: str) -> str:
    return (_PROMPT_DIR / name).read_text().strip()


def _render(template: str, **values: object) -> str:
    try:
        return template.format(**values)
    except KeyError as exc:
        raise ValueError(f"unknown RC prompt placeholder: {exc.args[0]}") from exc


def load_prompt_set(name: str) -> PromptSet:
    normalized = name.strip().lower()
    if normalized == "trained":
        return PromptSet(
            name="trained",
            reasoning=_read("trained_reasoning.txt"),
            summarization=_read("trained_summarization.txt"),
            empty_reasoning_cache="(empty — solve from scratch)",
            empty_summary_cache="(empty)",
        )
    if normalized == "base":
        return PromptSet(
            name="base",
            reasoning=_read("base_reasoning.txt"),
            summarization=_read("base_summarization.txt"),
            empty_reasoning_cache="(no previous notes — solve from scratch)",
            empty_summary_cache="(no previous notes — solve from scratch)",
        )
    raise ValueError(f"unknown RC prompt set: {name!r}; expected 'trained' or 'base'")


__all__ = ["PromptSet", "load_prompt_set"]
