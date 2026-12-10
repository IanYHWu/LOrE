"""Build an offline warm-start context buffer JSONL from saved LOrE traces.

The context buffer (``training/meta_reason_rl/buffer/trajectory_buffer.py``) can
optionally be warm-started from a JSONL of ``BufferedTrajectory`` rows generated
from offline ``inference.lore.run`` / ``inference.lore.run_dual`` rollouts.

Reconstruction re-parses each completed layer's executor ``raw`` output with
``inference.lore.parsers.extract_summary`` so ``render_frontier`` yields
identical conditioning text at RL rollout time.

Usage::

    python -m training.meta_reason_rl.buffer.build_trajectory_buffer \\
        --traces outputs/traces_A.jsonl outputs/traces_B.jsonl \\
        --out outputs/lore_buffer_warmstart.jsonl

Then point the RL run at it: ``meta_reasoning.buffer.warmstart_path=<out>`` (or
``export MR_BUFFER_WARMSTART=<out>``) with ``meta_reasoning.buffer.enable=true``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from inference.lore.parsers import extract_summary
from inference.lore.prompts import Exploration
from training.meta_reason_rl.prompt_sets import resolve_prompt_set

from training.meta_reason_rl.buffer.trajectory_buffer import (
    BufferedTrajectory,
    TrajectoryBuffer,
    problem_key,
)


def reconstruct_layers(traj: dict, label_re=None) -> list[list[Exploration]]:
    """``layers[k]`` = surviving ``Exploration`` objects for layer ``k+1``, in
    ``direction_idx`` order. Mirrors ``orchestrator._run_e``: an E whose ``raw`` has no
    ``<summary>`` yields ``exp=None`` and is dropped; only a non-empty layer is kept.

    ``label_re`` is the trace corpus's E summary label (``None`` = v3's "Step N:")."""
    by_layer: dict[int, list[tuple[int, Exploration]]] = {}
    for s in traj.get("steps") or []:
        if s.get("role") != "e":
            continue
        parsed = extract_summary(s.get("raw") or "", label_re=label_re)
        if parsed is None:
            continue
        exp = Exploration(
            direction_text=s.get("direction", "") or "",
            detailed=parsed["detailed"],
            rationale=parsed["rationale"],
            core_result=parsed["core_result"],
            direction_idx=s.get("direction_idx"),
        )
        by_layer.setdefault(int(s.get("layer_idx", 0)), []).append(
            (int(s.get("direction_idx", 0)), exp)
        )
    layers: list[list[Exploration]] = []
    for li in sorted(by_layer):
        exps = [e for _, e in sorted(by_layer[li], key=lambda t: t[0])]
        layers.append(exps)
    return layers


def terminal_answer(traj: dict) -> str | None:
    """Final-answer body for provenance only (never used as conditioning context)."""
    fa = [s for s in (traj.get("steps") or []) if s.get("role") == "fa"]
    if fa:
        raw = fa[-1].get("raw") or ""
        return raw.rsplit("</think>", 1)[1].strip() if "</think>" in raw else raw.strip()
    finals = traj.get("finals")
    if isinstance(finals, list) and finals:
        return str(finals[-1])
    if isinstance(finals, str):
        return finals
    return None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", nargs="+", required=True,
                    help="LOrE rollout JSONL file(s) to convert.")
    ap.add_argument("--out", required=True, help="output warm-start JSONL path.")
    ap.add_argument("--prompt-set", choices=("lore", "base"), default="lore",
                    help="Prompt set the traces were rolled with (default: lore).")
    ap.add_argument("--min-layers", type=int, default=1,
                    help="drop trajectories with fewer than this many surviving layers "
                         "(default 1: a 0-layer entry covers a problem but offers no "
                         "prefix, so it would only ever roll from scratch).")
    ap.add_argument("--max-per-problem", type=int, default=8,
                    help="per-problem slot cap stamped into the buffer (default 8). "
                         "With one trajectory per problem this never truncates.")
    ap.add_argument("--max-sampled-step", type=int, default=4,
                    help="stamped into the .meta.json sidecar only; the real value is "
                         "taken from the RL config when the warm-start is loaded.")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    label_re = getattr(resolve_prompt_set(args.prompt_set), "SUMMARY_LABEL_RE", None)
    buf = TrajectoryBuffer(max_per_problem=args.max_per_problem,
                           max_sampled_step=args.max_sampled_step)

    n_in = n_kept = n_drop_empty = 0
    term = Counter()
    depths: list[int] = []
    keys_seen: set[str] = set()
    dup_keys = 0
    for path in args.traces:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line)
                n_in += 1
                layers = reconstruct_layers(t, label_re)
                if len(layers) < args.min_layers:
                    n_drop_empty += 1
                    continue
                problem = t["problem"]
                key = problem_key(problem)
                bt = BufferedTrajectory(
                    key=key,
                    problem=problem,
                    layers=layers,
                    termination=t.get("termination_reason", "terminated"),
                    terminal_answer=terminal_answer(t),
                    reward=None,                       # offline / ungraded
                    origin="offline",
                    version=-1,
                )
                # Hard self-check: the persisted key MUST re-derive from the persisted
                # problem (the trainer's resume integrity gate recomputes exactly this).
                assert problem_key(bt.problem) == bt.key, "key/problem mismatch"
                if key in keys_seen:
                    dup_keys += 1
                keys_seen.add(key)
                buf.update(bt)
                depths.append(len(layers))
                term[bt.termination] += 1
                n_kept += 1

    buf.save_jsonl(args.out)

    n_problems = buf.num_problems()
    mean_depth = sum(depths) / max(len(depths), 1)
    print(f"[build_trajectory_buffer] read {n_in} trajectories from {len(args.traces)} file(s)")
    print(f"  kept {n_kept} | dropped {n_drop_empty} (<{args.min_layers} layer)")
    print(f"  buffer: {n_problems} problems / {len(buf)} trajectories "
          f"(dup keys pooled: {dup_keys})")
    print(f"  layer depth: mean {mean_depth:.2f}, min {min(depths, default=0)}, "
          f"max {max(depths, default=0)}")
    print(f"  termination mix: {dict(term)}")
    print(f"  wrote {args.out} (+ .meta.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
