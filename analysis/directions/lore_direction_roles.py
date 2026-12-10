#!/usr/bin/env python3
"""Label the directions of LOrE harness runs with the pass-2 roles, round by round.

In a LOrE run the directions are explicit: each round, the orchestrator hands every executor one
direction brief. So there is no extraction pass: each brief is taken as one direction, and pass 2
gives it one role (``new_approach`` / ``continuation`` / ``verification``) against the directions
of earlier rounds, with the same role definitions and decision rule as the CoT pass 2
(``octile_prompts.ROUND_SYSTEM_PROMPT``). One call per round; rounds are labelled in order.

Input is the rollout JSONL written by ``inference/lore/run.py`` (one object per trajectory, with
``steps``). One trajectory per problem is labelled: the one with ``--sample-idx`` (default 0), so
the choice never depends on score, length or content. Output, per trajectory,
``<output-dir>/rounds/<name>.jsonl`` (one line per round, resumable) and, when every round is
labelled, ``<output-dir>/runs/<name>.json``. Summarise with ``summarize_lore_direction_roles``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from .octile_extract import _parse
from .octile_prompts import ROUND_SYSTEM_PROMPT, make_round_prompt
from .octile_schema import Pass2Annotation
from .utils import read_checkpoint, safe_name, sha256_file

PROMPT_VERSION = "lore-round-pass2-v1"


def rounds_of(row: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The direction briefs of each round, in round and slot order.

    Executor steps carry ``layer_idx`` (1-based) and ``direction_idx`` (slot). Round ``R`` is
    ``layer_idx - 1`` and slot ``x`` is a letter, matching the "Exploration Rx" names the
    orchestrator itself uses.
    """
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for step in row.get("steps", []):
        if step.get("role") != "e":
            continue
        layer, slot = int(step["layer_idx"]), int(step["direction_idx"])
        by_layer.setdefault(layer, []).append(
            {
                "id": f"Exploration {layer - 1}{chr(ord('a') + slot)}",
                "slot": slot,
                "text": (step.get("direction") or "").strip(),
            }
        )
    rounds = []
    for layer in sorted(by_layer):
        directions = sorted(by_layer[layer], key=lambda d: d["slot"])
        if any(not d["text"] for d in directions):
            raise ValueError(f"empty direction brief in layer {layer}")
        rounds.append(directions)
    return rounds


def load_scores(paths: list[Path], threshold: float) -> dict[tuple[str, int], dict[str, Any]]:
    """Per-trajectory outcome from judge JSONL: ``correct`` (bool) or ``score``/``max_score``.

    Rubric scores count as correct when ``score / max_score >= threshold``.
    """
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for path in paths:
        for row in read_checkpoint(path):
            key = (row["problem_id"], int(row["sample_idx"]))
            if "correct" in row and row["correct"] is not None:
                rec = {"correct": bool(row["correct"]), "score": float(bool(row["correct"]))}
            elif row.get("score") is not None and (row.get("max_score") or row.get("rubric_max")):
                frac = float(row["score"]) / float(row.get("max_score") or row["rubric_max"])
                rec = {"correct": frac >= threshold - 1e-9, "score": frac}
            else:
                continue
            if key in out and out[key] != rec:
                raise ValueError(f"conflicting scores for {key}")
            out[key] = rec
    return out


def select(rows: list[dict[str, Any]], sample_idx: int) -> list[dict[str, Any]]:
    """One trajectory per problem: the one with ``sample_idx``; every problem must have it."""
    problems = sorted({r["problem_id"] for r in rows})
    chosen = {r["problem_id"]: r for r in rows if int(r["sample_idx"]) == sample_idx}
    missing = [p for p in problems if p not in chosen]
    if missing:
        raise ValueError(f"{len(missing)} problems have no sample {sample_idx}: {missing[:5]}")
    return [chosen[p] for p in problems]


async def label_run(
    client: Any, args: argparse.Namespace, row: dict[str, Any], outcome: dict[str, Any] | None,
    sem: asyncio.Semaphore,
) -> str:
    name = safe_name(f"{row['problem_id']}__{row['sample_idx']}")
    final_path = args.output_dir / "runs" / f"{name}.json"
    if final_path.exists():
        return f"{name} (done)"
    rounds = rounds_of(row)
    ckpt = args.output_dir / "rounds" / f"{name}.jsonl"
    done = read_checkpoint(ckpt)
    for r, rec in enumerate(done):
        if rec["prompt_version"] != PROMPT_VERSION or [d["id"] for d in rec["directions"]] != [
            d["id"] for d in rounds[r]
        ]:
            raise ValueError(f"checkpoint {ckpt} round {r} does not match this run or prompt")
    prior = [d for rec in done for d in rec["directions"]]
    async with sem:
        with ckpt.open("a") as fh:
            for r in range(len(done), len(rounds)):
                directions = rounds[r]

                def one_role_each(parsed: Pass2Annotation, n: int = len(directions)) -> None:
                    if len(parsed.roles) != n:
                        raise ValueError(
                            f"expected exactly {n} roles, one per numbered direction, got {len(parsed.roles)}"
                        )

                parsed = await _parse(
                    client,
                    args,
                    ROUND_SYSTEM_PROMPT,
                    make_round_prompt(
                        problem=row["problem"], prior=prior, round_idx=r, directions=directions
                    ),
                    Pass2Annotation,
                    one_role_each,
                )
                labelled = [
                    {"id": d["id"], "text": d["text"], "role": role}
                    for d, role in zip(directions, parsed.roles)
                ]
                rec = {"prompt_version": PROMPT_VERSION, "round": r, "directions": labelled}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.append(rec)
                prior += labelled
    payload = {
        "metadata": {
            "prompt_version": PROMPT_VERSION,
            "problem_id": row["problem_id"],
            "sample_idx": int(row["sample_idx"]),
            "judge_model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "termination_reason": row.get("termination_reason"),
            "num_rounds": len(rounds),
            "num_directions": sum(len(x) for x in rounds),
            "outcome": outcome,
        },
        "rounds": [{"round": rec["round"], "directions": rec["directions"]} for rec in done],
    }
    tmp = final_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, final_path)
    return name


async def amain(args: argparse.Namespace) -> None:
    rows = [r for path in args.rollouts for r in read_checkpoint(path)]
    selected = select(rows, args.sample_idx)
    scores = load_scores(args.scores, args.correct_threshold) if args.scores else {}
    if args.scores:
        missing = [(r["problem_id"], r["sample_idx"]) for r in selected
                   if (r["problem_id"], int(r["sample_idx"])) not in scores]
        if missing:
            raise ValueError(f"{len(missing)} selected runs have no score: {missing[:5]}")
    n_rounds = [len(rounds_of(r)) for r in selected]
    print(
        f"{len(selected)} runs (one per problem, sample {args.sample_idx}); "
        f"{sum(n_rounds)} rounds; {sum(1 for n in n_rounds if n == 0)} runs with no executor round",
        flush=True,
    )
    for sub in ("rounds", "runs"):
        (args.output_dir / sub).mkdir(parents=True, exist_ok=True)
    manifest = {
        "prompt_version": PROMPT_VERSION,
        "selection": f"one run per problem: sample_idx == {args.sample_idx}",
        "rollouts": [{"path": str(p), "sha256": sha256_file(p)} for p in args.rollouts],
        "scores": [{"path": str(p), "sha256": sha256_file(p)} for p in args.scores],
        "correct_threshold": args.correct_threshold,
        "judge_model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "runs": [[r["problem_id"], int(r["sample_idx"])] for r in selected],
    }
    mpath = args.output_dir / "manifest.json"
    if mpath.exists() and json.loads(mpath.read_text()) != manifest:
        raise ValueError(f"{mpath} exists with different inputs; use a new --output-dir")
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    if args.dry_run:
        r0 = next(r for r in selected if rounds_of(r))
        rounds = rounds_of(r0)
        print(ROUND_SYSTEM_PROMPT, "\n\n=====\n")
        print(make_round_prompt(problem=r0["problem"], prior=[dict(d, role="new_approach") for d in rounds[0]],
                                round_idx=1, directions=rounds[1] if len(rounds) > 1 else rounds[0]))
        return

    from openai import AsyncOpenAI

    client = AsyncOpenAI(max_retries=2, timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    failed = 0
    try:
        tasks = [
            label_run(client, args, r, scores.get((r["problem_id"], int(r["sample_idx"]))), sem)
            for r in selected
        ]
        for fut in asyncio.as_completed(tasks):
            try:
                print("done", await fut, flush=True)
            except Exception as exc:  # noqa: BLE001 - report and keep the other runs going
                failed += 1
                print("FAILED", type(exc).__name__, exc, flush=True)
    finally:
        await client.close()
    if failed:
        raise SystemExit(f"{failed} runs failed; rerun to resume")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", type=Path, nargs="+", required=True, help="LOrE rollout JSONL file(s)")
    parser.add_argument("--scores", type=Path, nargs="*", default=[],
                        help="judge JSONL(s) with problem_id, sample_idx and correct or score/max_score")
    parser.add_argument("--correct-threshold", type=float, default=5 / 7,
                        help="rubric fraction counted as correct (default 5/7)")
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--concurrency", type=int, default=32, help="runs labelled at once")
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true", help="print one prompt and exit")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(amain(parse_args()))
