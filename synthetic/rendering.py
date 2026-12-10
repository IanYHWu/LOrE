"""Text rendering and target assembly for the standalone v4 pipeline.

This module deliberately has no dependency on phase schemas or model clients.
It is safe to use from the online walker, deferred synthesis, assembly, and
offline analysis tools.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
_DIRECTION_RE = re.compile(
    r"<\s*/?\s*direction\b[^>]*>",
    re.IGNORECASE,
)
_TERMINATE_RE = re.compile(
    r"<\s*/?\s*terminate\b[^>]*>",
    re.IGNORECASE,
)


def load_prompt(name: str) -> str:
    """Load one version-controlled prompt from ``prompts/``."""

    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def post_think(text: str) -> str:
    """Return only durable post-reasoning content from a model response."""

    if THINK_CLOSE in text:
        return text.rsplit(THINK_CLOSE, 1)[1].strip()
    return text.strip()


def clean_prose(text: str) -> str:
    """Remove structural tokens that may not appear inside generated prose."""

    cleaned = post_think(text)
    cleaned = _DIRECTION_RE.sub("", cleaned)
    return cleaned.strip()


def direction_tags(directions: Iterable[str]) -> str:
    """Render exact selected directions in their final MR output format."""

    blocks: list[str] = []
    for direction in directions:
        body = _DIRECTION_RE.sub("", str(direction)).strip()
        if body:
            blocks.append(f"<direction>\n{body}\n</direction>")
    return "\n".join(blocks)


def assemble_mr_target(
    stocktake: str,
    deliberation: str,
    directions: Iterable[str],
) -> str:
    """Assemble a non-terminal MR target from two sequential continuations."""

    first = clean_prose(stocktake)
    second = clean_prose(deliberation)
    narrative = "\n\n".join(x for x in (first, second) if x).strip()
    tags = direction_tags(directions)
    if not narrative:
        raise ValueError("MR target requires non-empty narrative")
    if not tags:
        raise ValueError("non-terminal MR target requires at least one direction")
    target = f"{THINK_OPEN}\n{narrative}\n{THINK_CLOSE}\n{tags}"
    if _TERMINATE_RE.search(target):
        raise ValueError("MR target contains a forbidden control tag")
    return target


def assemble_termination_target(cot: str, rationale: str) -> str:
    """Assemble v4 termination: completed thinking and zero directions.

    ``<terminate>`` is explicitly forbidden.  The inference signal is the
    absence of ``<direction>`` blocks after a completed ``</think>``.
    """

    if _TERMINATE_RE.search(cot) or _TERMINATE_RE.search(rationale):
        raise ValueError("termination prose contains a forbidden control tag")
    cot_body = clean_prose(cot)
    rationale_body = clean_prose(rationale)
    if not cot_body:
        raise ValueError("termination target requires non-empty CoT")
    if not rationale_body:
        raise ValueError("termination target requires non-empty rationale")
    target = f"{THINK_OPEN}\n{cot_body}\n{THINK_CLOSE}\n{rationale_body}"
    if _DIRECTION_RE.search(target) or _TERMINATE_RE.search(target):
        raise ValueError("termination target contains a forbidden control tag")
    return target


def render_user_mr(problem: str, frontier: str, trigger: str | None = None) -> str:
    trigger = trigger or load_prompt("mr_trigger.txt").strip()
    return f"{problem.strip()}\n\nExploration so far:\n{frontier.strip()}\n\n{trigger}"


def render_user_e(
    problem: str,
    frontier: str,
    direction: str,
    trigger: str | None = None,
) -> str:
    trigger = trigger or load_prompt("e_trigger.txt").strip()
    return (
        f"{problem.strip()}\n\nExploration so far:\n{frontier.strip()}\n\n"
        f"Direction to explore:\n{direction.strip()}\n\n{trigger}"
    )


def render_user_fa(problem: str, frontier: str, trigger: str | None = None) -> str:
    trigger = trigger or load_prompt("fa_trigger.txt").strip()
    return f"{problem.strip()}\n\nExploration so far:\n{frontier.strip()}\n\n{trigger}"


def _value(item: Any, name: str, default: Any = "") -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def render_frontier(entries: Iterable[Any]) -> str:
    """Render retained F4 summaries into a stable visible frontier.

    Entries may be dataclasses or mappings.  The renderer intentionally accepts
    the small field protocol rather than importing phase schemas, keeping it
    usable by standalone assembly and audit scripts.
    """

    grouped: dict[int, list[Any]] = defaultdict(list)
    for entry in entries:
        grouped[int(_value(entry, "layer_idx", 0))].append(entry)
    if not grouped:
        return "(none — this is the first exploration layer.)"

    blocks: list[str] = []
    for layer_idx in sorted(grouped):
        layer_entries = sorted(
            grouped[layer_idx],
            key=lambda x: (
                int(_value(x, "direction_idx", 0)),
                str(_value(x, "candidate_id", "")),
            ),
        )
        rendered: list[str] = []
        for slot, entry in enumerate(layer_entries):
            suffix = chr(ord("a") + slot) if slot < 26 else f"#{slot}"
            exploration_id = str(
                _value(entry, "exploration_id", f"{layer_idx}{suffix}")
            )
            direction = str(_value(entry, "direction", "")).strip()
            summary = str(
                _value(entry, "detailed_summary", _value(entry, "summary", ""))
            ).strip()
            rationale = str(_value(entry, "rationale", "")).strip()
            core_result = str(_value(entry, "core_result", "")).strip()
            headline = f"Exploration {exploration_id}:"
            if direction:
                headline += f"\n  Direction explored: {direction}"
            rendered.append(
                f"{headline}\n"
                f"  Found: {summary}\n"
                f"  Rationale: {rationale}\n"
                f"  Core result: {core_result}"
            )
        blocks.append(f"Layer {layer_idx}:\n" + "\n\n".join(rendered))
    return "\n\n".join(blocks)


def summary_block(
    *, layer_idx: int, detailed_summary: str, rationale: str, core_result: str
) -> str:
    """Render an execution's durable frontier entry, as trained on.

    Says "Layer" rather than "Step" so the trained vocabulary matches the rest
    of the pipeline -- `layer_idx`, `render_frontier`'s "Layer N", and DESIGN --
    instead of introducing a synonym in the one place the model reads.
    """

    return (
        "<summary>\n"
        f"Layer {layer_idx}: {detailed_summary.strip()}\n\n"
        f"Rationale: {rationale.strip()}\n\n"
        f"Core result: {core_result.strip()}\n"
        "</summary>"
    )
