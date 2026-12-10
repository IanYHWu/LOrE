"""Rollout manager for a LOrE policy using the canonical LOrE prompt set.

Inherits the multi-turn RL orchestration machinery from
``MetaReasoningFlatManagerV3`` and locks prompt rendering to
``inference.lore.prompts`` (which reuses ``synthetic/`` renderers so
midtraining, RL, and inference cannot drift).

The frozen executor (``e_prompt_set``) defaults to ``same``, i.e. the executor
receives the same LOrE prompt format and is served over an external
OpenAI-compatible vLLM endpoint so its weights remain frozen while the
orchestrator policy trains.
"""
from __future__ import annotations

from training.meta_reason_rl.flat_rollout_v3 import MetaReasoningFlatManagerV3


class MetaReasoningFlatManagerV4(MetaReasoningFlatManagerV3):
    """LOrE rollout manager bound to the canonical LOrE prompt set."""

    default_prompt_set = "lore"
    lock_prompt_set = False


__all__ = ["MetaReasoningFlatManagerV4"]
