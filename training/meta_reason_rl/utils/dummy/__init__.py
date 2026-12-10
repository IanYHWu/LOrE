"""Dry-run (dummy rollout) helpers for the v3 (MR / E / FA) flat rollout.

Driven by ``meta_reasoning.use_dummy``: format-correct canned MR/E/FA completions
(``generate``), an automated format check over the parsed structures (``check``),
and a readable .txt rendering of the rollouts (``render``). The orchestration that
wires these into the rollout lives in ``meta_reason_rl.flat_rollout_v3`` (the
manager's ``_dummy_generate`` / ``_dump`` hooks); everything format-specific lives
here.
"""
from .check import check_dummy_branch_format
from .generate import (
    count_frontier_layers,
    dummy_e_text,
    dummy_fa_text,
    dummy_mr_text,
)
from .render import render_dummy_branch, render_dummy_header

__all__ = [
    "count_frontier_layers",
    "dummy_mr_text",
    "dummy_e_text",
    "dummy_fa_text",
    "check_dummy_branch_format",
    "render_dummy_header",
    "render_dummy_branch",
]
