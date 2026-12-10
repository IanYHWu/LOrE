"""Automated format check for v3 dry-run rollouts (meta_reasoning.use_dummy).

Validates a post-run branch's PARSED structures (not the dumped text) against the
v3 (MR / E / FA) contract the trainer relies on. Consumed by
``meta_reason_rl.flat_rollout_v3.MetaReasoningFlatManagerV3._dump``.
"""
from __future__ import annotations

from inference.lore.parsers import extract_directions, extract_summary, split_think


def check_dummy_branch_format(br, expect_directions=None, expect_terminate_layer=None) -> list[str]:
    """Automated format check over a (post-run) branch's PARSED structures — not the
    text file. Returns a list of human-readable problems; empty == all good.

    Verifies the v3 contract the trainer relies on:
      - the frontier parsed into the expected number of layers / explorations;
      - every Exploration has a non-empty detailed + core_result (the summary parsed);
      - a terminated/completed branch produced a non-empty FA terminal answer;
      - the recorded trace's MR / E / FA texts re-parse correctly (round-trip).

    When ``expect_directions`` / ``expect_terminate_layer`` are given (the dry-run
    config knobs), it ADDITIONALLY checks the EXPECTED DRY-RUN SHAPE — each folded
    layer has exactly ``expect_directions`` explorations, and the branch terminated at
    ``expect_terminate_layer``. This is what catches a corrupted layer-depth inference
    (e.g. a problem containing "Layer ") that would otherwise pass the
    only-validate-what-exists checks above.
    """
    problems: list[str] = []
    tag = f"branch[{br.idx}]"

    # 1) layers / explorations folded as expected.
    for li, layer in enumerate(br.layers, start=1):
        if not layer:
            problems.append(f"{tag} layer {li} is empty")
        if expect_directions is not None and len(layer) != expect_directions:
            problems.append(f"{tag} layer {li} has {len(layer)} explorations, "
                            f"expected {expect_directions} (dry-run fan-out)")
        for ei, exp in enumerate(layer):
            if not (exp.detailed or "").strip():
                problems.append(f"{tag} layer {li} exploration {ei} has empty 'detailed'")
            if not (exp.core_result or "").strip():
                problems.append(f"{tag} layer {li} exploration {ei} has empty 'core_result'")

    # 1b) dry-run shape: termination depth. A dummy run with terminate_layer=K folds
    # K-1 layers then terminates (frontier was empty when terminate_layer<=1).
    if expect_terminate_layer is not None and expect_terminate_layer > 0:
        exp_layers = max(0, expect_terminate_layer - 1)
        if br.num_layers_completed != exp_layers:
            problems.append(f"{tag} completed {br.num_layers_completed} layers, expected "
                            f"{exp_layers} (dry-run terminate_layer={expect_terminate_layer})")
        exp_term = "terminated" if exp_layers > 0 else "no_directions"
        if br.termination != exp_term:
            problems.append(f"{tag} termination={br.termination}, expected {exp_term} "
                            f"(dry-run terminate_layer={expect_terminate_layer})")

    # 2) terminal answer present iff we ran FA.
    if br.termination in ("terminated", "completed"):
        if br.layers and not (br.terminal_answer or "").strip():
            problems.append(f"{tag} {br.termination} branch has no FA terminal answer")
    elif br.termination in ("mr_truncated", "no_summary", "no_directions"):
        if br.terminal_answer:
            problems.append(f"{tag} {br.termination} branch unexpectedly has a terminal answer")

    # 3) round-trip the recorded trace text through the v3 parsers.
    for rec in (br.trace or []):
        if "mr_response" in rec:
            dirs = extract_directions(rec["mr_response"])
            if "</think>" not in rec["mr_response"]:
                problems.append(f"{tag} an MR response is missing </think>")
            # explorations recorded ⇒ this was a non-terminal MR ⇒ must have ≥1 direction
            if rec.get("explorations") and not dirs:
                problems.append(f"{tag} a non-terminal MR parsed to 0 directions")
        for ex in rec.get("explorations", []) or []:
            er = ex.get("e_response")
            if er is not None and ex.get("summary_ok") and extract_summary(er) is None:
                problems.append(f"{tag} an E response marked summary_ok failed to re-parse")
        if "fa_response" in rec:
            _, ans = split_think(rec["fa_response"])
            if not (ans or "").strip():
                problems.append(f"{tag} FA response has empty post-</think> answer")
    return problems


__all__ = ["check_dummy_branch_format"]
