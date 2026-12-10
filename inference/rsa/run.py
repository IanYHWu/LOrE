#!/usr/bin/env python3
"""Run recursive self-aggregation with one shared async-vLLM model.

Example::

    python -m inference.rsa.run --model MODEL --problems problems.jsonl \\
      --out rsa.jsonl --tp 1 --dp 8 \\
      --population-size 4 --subset-size 2 --rounds 8
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from inference.rc_rsa_runtime import (
    EndpointModelGenerator,
    RoleConfig,
    SharedModelGenerator,
    add_engine_args,
    build_engine,
    existing_keys,
    parse_thinking,
    read_problems,
)

from .pipeline import RSAConfig, run_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser, max_model_len=262144)
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--subset-size", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--parent-text",
        choices=("full", "public"),
        default="full",
        help=(
            "Payload propagated to aggregation rounds: the complete decoded "
            "trace or only the public text after </think>."
        ),
    )
    parser.add_argument(
        "--final-aggregation",
        action="store_true",
        default=False,
        help="Collapse all eligible final-population candidates into one answer.",
    )
    parser.add_argument(
        "--aggregate-every-round",
        action="store_true",
        default=False,
        help=(
            "Also aggregate every intermediate population into its own answer "
            "(finals[t+1] after round t) for a budget curve. Needs "
            "--final-aggregation; the extra answers do not feed later rounds."
        ),
    )
    parser.add_argument(
        "--public-parent-max-tokens",
        type=int,
        default=16384,
        help=(
            "Maximum token count for a post-</think> public parent. Longer "
            "answers are excluded, not truncated. Set 0 to disable the cap."
        ),
    )
    parser.add_argument(
        "--allow-fewer-parents",
        action="store_true",
        default=False,
        help=(
            "When fewer than K valid public parents survive, aggregate all "
            "survivors instead of terminating. Zero survivors still terminates."
        ),
    )
    parser.add_argument("--n-samples-per-problem", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=38912)
    parser.add_argument("--thinking", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--problems", required=True,
                        help="Input JSONL; every row needs a 'problem' string.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=False)
    return parser.parse_args()


async def _amain() -> int:
    args = parse_args()
    problems = read_problems(args.problems, limit=args.limit)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed = existing_keys(out_path) if args.resume else set()

    print(
        f"RSA problems={len(problems)} N={args.population_size} "
        f"K={args.subset_size} rounds={args.rounds} "
        f"parent_text={args.parent_text} "
        f"public_parent_max_tokens={args.public_parent_max_tokens or 'disabled'} "
        f"allow_fewer_parents={args.allow_fewer_parents} "
        f"final_aggregation={args.final_aggregation} "
        f"aggregate_every_round={args.aggregate_every_round} "
        f"model={args.model} tp={args.tp}",
        flush=True,
    )
    roles = {
        "actor": RoleConfig(
            args.temperature,
            args.top_p,
            args.max_tokens,
            parse_thinking(args.thinking),
        )
    }
    if args.endpoint:
        print(f"[{time.strftime('%H:%M:%S')}] connecting to shared endpoint", flush=True)
        engine = None
        generator = EndpointModelGenerator(
            args.endpoint,
            args.endpoint_model or args.model,
            roles,
            reasoning_efforts={"actor": args.reasoning_effort},
            thinking_kwarg=args.endpoint_thinking_kwarg,
            max_concurrency=args.max_concurrency,
            retries=args.retries,
        )
    else:
        print(f"[{time.strftime('%H:%M:%S')}] launching shared async engine", flush=True)
        engine = build_engine(args)
        generator = SharedModelGenerator(
            engine,
            roles,
            max_concurrency=args.max_concurrency,
            retries=args.retries,
        )
    print(f"[{time.strftime('%H:%M:%S')}] engine ready", flush=True)

    config = RSAConfig(
        population_size=args.population_size,
        subset_size=args.subset_size,
        rounds=args.rounds,
        seed=args.seed,
        parent_text=args.parent_text,
        final_aggregation=args.final_aggregation,
        aggregate_every_round=args.aggregate_every_round,
        allow_fewer_parents=args.allow_fewer_parents,
        public_parent_max_tokens=(
            args.public_parent_max_tokens or None
        ),
    )
    started = time.perf_counter()

    def progress(done, total, result):
        preview = (result.final_answer or "").replace("\n", " ")[:80]
        print(
            f"[{done}/{total}] pid={result.problem_id}/s{result.sample_idx} "
            f"rounds={result.rounds_completed} term={result.termination_reason} "
            f"t={result.wall_time_s:.1f}s | {preview}",
            flush=True,
        )

    written = 0
    try:
        with out_path.open("a") as output:
            async for result in run_batch(
                generator,
                problems,
                config=config,
                n_samples_per_problem=args.n_samples_per_problem,
                max_trajectories=args.max_trajectories,
                completed=completed,
                on_progress=progress,
            ):
                record = result.to_dict()
                record["model"] = args.model
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                written += 1
    finally:
        if args.endpoint:
            await generator.shutdown()
        else:
            await engine.shutdown()
    elapsed = time.perf_counter() - started
    print(f"wrote {written} trajectories to {out_path} in {elapsed:.1f}s", flush=True)
    return 0


def main() -> None:
    sys.exit(asyncio.run(_amain()))


if __name__ == "__main__":
    main()
