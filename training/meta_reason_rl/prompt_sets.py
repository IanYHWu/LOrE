"""Prompt-set resolution shared by LOrE RL rollouts and trajectory buffer tooling."""
from __future__ import annotations

import importlib

PROMPT_SETS = {
    "lore": "inference.lore.prompts",
    "v4": "inference.lore.prompts",
    "base": "inference.lore.prompts_base",
}


def resolve_prompt_set(name: str):
    """Import the prompt module for `name` (`lore` for midtrained checkpoints, `base` for untrained models)."""
    key = str(name or "lore").strip().lower()
    if key not in PROMPT_SETS:
        raise ValueError(
            f"unknown prompt_set {name!r}; expected one of {sorted(PROMPT_SETS)}"
        )
    return importlib.import_module(PROMPT_SETS[key])


__all__ = ["PROMPT_SETS", "resolve_prompt_set"]
