"""Readable .txt rendering of v3 dry-run rollouts (meta_reasoning.use_dummy).

Formats recorded branches (problem → per-layer MR + fan-out E + the separate FA
step) into a human-readable dump for eyeballing the canned MR/E/FA text and the
parsed structures. Consumed by ``meta_reason_rl.flat_rollout_v3.
MetaReasoningFlatManagerV3._dump``.
"""
from __future__ import annotations

from collections import Counter


def _box(title: str) -> str:
    return f"\n{'-' * 80}\n{title}\n{'-' * 80}\n"


def render_dummy_header(recorded, problems) -> str:
    """The dump header: run banner + branch/termination summary + format verdict."""
    term = Counter(br.termination for br in recorded)
    lines = [
        "=" * 80,
        "DRY-RUN (DUMMY) ROLLOUT DUMP — v3 (MR / E / FA) scaffold",
        "No real inference was run; every MR/E/FA completion is canned, "
        "format-correct text",
        "processed through the real tokenize→decode→parse path.",
        "=" * 80,
        f"branches: {len(recorded)} | terminations: {dict(term)}",
        f"format check: {'PASS — all rollouts adhere to the v3 format' if not problems else f'FAIL — {len(problems)} issue(s)'}",
    ]
    for p in problems[:50]:
        lines.append(f"  - {p}")
    lines.append("=" * 80)
    return "\n".join(lines) + "\n\n"


def render_dummy_branch(br) -> str:
    """One branch: problem, then each MR step with its fan-out E steps, then FA."""
    out = [_box(f"BRANCH {br.idx}  uid={br.uid}  termination={br.termination}  "
                f"reward={br.reward:.3f}  layers_completed={getattr(br, 'num_layers_completed', 0)}")]
    out.append(f"PROBLEM:\n{br.problem.strip()}\n")
    for rec in (br.trace or []):
        if "mr_response" in rec:
            li = rec.get("layer", "?")
            layer_label = int(li) + 1 if isinstance(li, int) else li
            out.append(_box(f"MR STEP (layer {layer_label})"))
            out.append(f"[MR prompt]\n{rec.get('mr_prompt', '').strip()}\n")
            out.append(f"[MR response]\n{rec.get('mr_response', '').strip()}\n")
            for ei, ex in enumerate(rec.get("explorations", []) or []):
                out.append(_box(f"  EXECUTION STEP (layer {layer_label}, "
                                f"direction {ei + 1})  summary_ok={ex.get('summary_ok')}"))
                out.append(f"  [direction]\n{(ex.get('direction') or '').strip()}\n")
                out.append(f"  [E response]\n{(ex.get('e_response') or '').strip()}\n")
        if "fa_response" in rec:
            out.append(_box("FINAL-ANSWER STEP"))
            out.append(f"[FA prompt]\n{rec.get('fa_prompt', '').strip()}\n")
            out.append(f"[FA response]\n{rec.get('fa_response', '').strip()}\n")
            out.append(f"[parsed final answer]\n{(rec.get('final_answer') or '').strip()}\n")
    return "".join(out) + "\n"


__all__ = ["render_dummy_header", "render_dummy_branch"]
