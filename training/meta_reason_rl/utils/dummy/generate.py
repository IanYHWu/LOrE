"""Format-correct canned completions for the v3 dry-run (meta_reasoning.use_dummy).

These produce the EXACT v3 (MR / E / FA) output shapes so that, when fed through the
real tokenize→decode→parse path during a dry-run, a format/tokenization regression
still surfaces. No model, no engine — pure string builders + a robust frontier-depth
counter. Consumed by ``meta_reason_rl.flat_rollout_v3.MetaReasoningFlatManagerV3.
_dummy_generate``.
"""
from __future__ import annotations

import re

# Count of completed layers in a prompt's frontier. We isolate the
# ``Exploration so far:`` block (the frontier render) and count only ``Layer N:``
# HEADERS at line start within it — NOT a bare ``prompt.count("Layer ")`` over the
# whole chat prompt, which a problem statement containing "Layer " would corrupt
# (early dummy termination, drifting E step numbers, wrong FA layer count).
_FRONTIER_MARKER = "Exploration so far:"
_LAYER_HEADER_RE = re.compile(r"^Layer \d+:", re.MULTILINE)


def count_frontier_layers(prompt: str) -> int:
    """Number of completed layers in the prompt's frontier block (0 if none)."""
    if _FRONTIER_MARKER not in prompt:
        return 0
    # The frontier follows the LAST marker; the trailing trigger that follows it has
    # no ``Layer N:`` headers, so counting headers from here on is safe.
    frontier = prompt.rsplit(_FRONTIER_MARKER, 1)[1]
    return len(_LAYER_HEADER_RE.findall(frontier))


def dummy_mr_text(layer_1based: int, num_directions: int, terminate: bool) -> str:
    """A format-correct MR completion. Terminating MR = ``</think>`` + zero
    ``<direction>`` blocks (a stop-rationale). Non-terminal = ``</think>`` +
    ``num_directions`` ``<direction>`` blocks."""
    if terminate:
        return (f"<think>This is the meta-reasoning trace from MR Step {layer_1based}. "
                f"I have explored enough; nothing further is worth checking.</think>\n"
                f"The exploration is complete: every promising direction has been "
                f"executed and the results are consistent, so no additional "
                f"exploration is required.")
    blocks = "\n".join(
        f"<direction>Direction {layer_1based}.{i + 1}: this is a dummy direction "
        f"proposed at MR Step {layer_1based} describing what to try next.</direction>"
        for i in range(max(1, num_directions))
    )
    return (f"<think>This is the meta-reasoning trace from MR Step {layer_1based}. "
            f"I will propose {max(1, num_directions)} direction(s) to explore "
            f"next.</think>\n{blocks}")


def dummy_e_text(direction: str, step_1based: int, label: str | None = None) -> str:
    """A format-correct E completion: ``</think>`` + one 3-part ``<summary>`` block.
    Echoes a snippet of the direction so the dump is legible and traceable.

    ``label`` is the corpus's leading detailed-summary label, which the parser
    strips (``prompts.summary_label(n)``): v3 trains ``"Step N: "`` and v4
    ``"Layer N: "``. Defaulting to the v3 form keeps existing callers unchanged.
    Emitting the RIGHT one matters: it is what makes a dry-run exercise the real
    label-stripping path rather than skipping past it.
    """
    snippet = " ".join((direction or "").split()[:12])
    label = f"Step {step_1based}: " if label is None else label
    return (f"<think>This is the execution trace from Execution Step {step_1based}, "
            f"exploring: {snippet}</think>\n"
            f"<summary>\n{label}This is a dummy detailed summary of the "
            f"work done at Execution Step {step_1based}; it reports what the direction "
            f"establishes in full technical detail.\n\n"
            f"Rationale: This is why Execution Step {step_1based} matters for solving "
            f"the overall problem.\n\n"
            f"Core result: Dummy core result {step_1based} (the concrete finding).\n"
            f"</summary>")


def dummy_fa_text(num_layers: int) -> str:
    """A format-correct FA completion: ``</think>`` + a plain final answer (no tags)."""
    return (f"<think>This is the final-answer trace. I will now compose the complete "
            f"solution from the {num_layers} completed layer(s) of exploration.</think>\n"
            f"This is a dummy final solution assembled from {num_layers} layer(s) of "
            f"exploration. The complete, self-contained answer is: 42.")


__all__ = ["count_frontier_layers", "dummy_mr_text", "dummy_e_text", "dummy_fa_text"]
