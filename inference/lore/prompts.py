"""LOrE prompt layer — delegates to the synthetic data pipeline's renderers.

Parity by construction: the trigger texts and the frontier/user-turn renderers
are imported directly from ``synthetic.rendering`` rather than restated here, so
midtraining data generation, RL rollouts, and inference cannot drift.

The only code here is the shape adapter: ``inference.lore.orchestrator`` holds
the frontier as ``list[list[Exploration]]`` (layer -> explorations), while
``synthetic.rendering.render_frontier`` consumes a flat iterable of entries
carrying their own ``layer_idx``.

This module implements the prompt-module protocol consumed by both
``inference.lore.orchestrator`` and ``training.meta_reason_rl.flat_rollout_v3``:
``MR/E/FA_TRIGGER``, ``NO_PREV``, ``Exploration``, ``LAYER_BASE``,
``SUMMARY_LABEL_RE``, ``summary_label``, ``render_frontier`` and
``render_user_{mr,e,fa}``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from synthetic.rendering import (
    load_prompt,
    render_frontier as _v4_render_frontier,
    render_user_e as _v4_render_user_e,
    render_user_fa as _v4_render_user_fa,
    render_user_mr as _v4_render_user_mr,
    summary_block as _v4_summary_block,
)


@dataclass
class Exploration:
    """One explored direction's rendered content within a layer."""

    direction_text: str
    detailed: str
    rationale: str = ""
    core_result: str = ""
    direction_idx: int | None = None

MR_TRIGGER = load_prompt("mr_trigger.txt").strip()
E_TRIGGER = load_prompt("e_trigger.txt").strip()
FA_TRIGGER = load_prompt("fa_trigger.txt").strip()

# v4 renders an empty frontier via render_frontier([]) -- kept as a named
# constant only for parity assertions and debugging.
NO_PREV = _v4_render_frontier([])

# v4 labels the first explored layer "Layer 0:" (v3 says "Layer 1:").
LAYER_BASE = 0

# E summaries open with "Layer N: <detailed>" (synthetic/rendering.py:summary_block).
# The frontier carries the bare detailed text after "Found:", so the label is
# stripped when a generated summary is parsed back into an Exploration.
SUMMARY_LABEL_RE = re.compile(r"^\s*Layer\s+\d+\s*:\s*", re.IGNORECASE)


def summary_label(layer_idx: int) -> str:
    """The literal label ``SUMMARY_LABEL_RE`` strips, for layer ``layer_idx``."""
    return f"Layer {layer_idx}: "


def summary_block(*, layer_idx: int, detailed_summary: str, rationale: str,
                  core_result: str) -> str:
    """The corpus builder's own E ``<summary>`` renderer, re-exported.

    Only synthetic producers need it (the RL dry-run); re-exported here so they
    read the shape from the same place the corpus was built with.
    """
    return _v4_summary_block(layer_idx=layer_idx, detailed_summary=detailed_summary,
                             rationale=rationale, core_result=core_result)


def render_frontier(layers: list[list[Exploration]]) -> str:
    """Flatten nested per-layer explorations into LOrE entries and render.

    ``layer_idx`` is 0-based: the first explored layer is rendered as
    ``Layer 0:`` / ``Exploration 0a:``.
    """
    entries = []
    for layer_idx, layer in enumerate(layers):
        for slot, exp in enumerate(layer):
            # Label each exploration by the slot its direction held in the MR
            # turn that proposed it (matching synthetic/phases/f4.py), so a
            # sibling whose E produced no summary leaves a gap (e.g. 0a, 0c)
            # rather than renaming explorations cited later in the frontier.
            d_idx = slot if exp.direction_idx is None else int(exp.direction_idx)
            suffix = chr(ord("a") + d_idx) if 0 <= d_idx < 26 else f"d{d_idx}"
            entries.append({
                "exploration_id": f"{layer_idx}{suffix}",
                "layer_idx": layer_idx,
                "direction_idx": d_idx,
                "direction": exp.direction_text,
                "detailed_summary": exp.detailed,
                "rationale": exp.rationale,
                "core_result": exp.core_result,
            })
    return _v4_render_frontier(entries)


def render_user_mr(problem: str, frontier_text: str, trigger: str = MR_TRIGGER) -> str:
    return _v4_render_user_mr(problem, frontier_text, trigger)


def render_user_e(problem: str, frontier_text: str, direction: str,
                  trigger: str = E_TRIGGER) -> str:
    return _v4_render_user_e(problem, frontier_text, direction, trigger)


def render_user_fa(problem: str, frontier_text: str, trigger: str = FA_TRIGGER) -> str:
    return _v4_render_user_fa(problem, frontier_text, trigger)


__all__ = [
    "MR_TRIGGER", "E_TRIGGER", "FA_TRIGGER", "NO_PREV", "Exploration",
    "LAYER_BASE", "SUMMARY_LABEL_RE", "summary_label", "summary_block",
    "render_frontier", "render_user_mr", "render_user_e", "render_user_fa",
]
