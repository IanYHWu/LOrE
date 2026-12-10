#!/usr/bin/env python3
"""Run single-branch RC inference with one shared async-vLLM model.

Example::

    python -m inference.rc.run --model MODEL --prompt-set trained \\
      --problems problems.jsonl --out rc.jsonl --tp 1 --dp 8 --rounds 4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from .pipeline import RCConfig, run_batch
from .prompts import load_prompt_set
from inference.rc_rsa_runtime import (
    EndpointModelGenerator,
    RoleRoutedGenerator,
    RoleConfig,
    SharedModelGenerator,
    add_engine_args,
    build_engine,
    existing_keys,
    parse_thinking,
    read_problems,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_args(parser, max_model_len=131072)
    parser.add_argument("--prompt-set", choices=("trained", "base"), required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--summarize-final", action="store_true", default=False,
                        help="Also summarize the last actor response (normally wasted).")
    parser.add_argument("--every-round-finals", action="store_true", default=False,
                        help="Record every round's candidate in finals (budget curves).")
    parser.add_argument("--n-samples-per-problem", type=int, default=1)
    parser.add_argument("--actor-temperature", type=float, default=1.0)
    parser.add_argument("--actor-top-p", type=float, default=1.0)
    parser.add_argument("--actor-max-tokens", type=int, default=38912)
    parser.add_argument("--actor-thinking", choices=("auto", "on", "off"),
                        default="auto")
    parser.add_argument("--actor-reasoning-effort", default="high")
    parser.add_argument("--summary-temperature", type=float, default=1.0)
    parser.add_argument("--summary-top-p", type=float, default=1.0)
    parser.add_argument("--summary-max-tokens", type=int, default=4096)
    parser.add_argument("--summary-thinking", choices=("auto", "on", "off"),
                        default="off")
    parser.add_argument("--summary-reasoning-effort", default="low")
    parser.add_argument("--summary-require-think-close", action="store_true",
                        default=False,
                        help="Cache only the text after </think>; a summary that "
                             "never closes </think> is invalid (thinking summarizer).")
    parser.add_argument("--summary-attempts", type=int, default=1,
                        help="Summary samples tried before the trajectory stops "
                             "as invalid_summary.")
    parser.add_argument(
        "--summarizer-endpoint",
        default=None,
        help="Optional separate OpenAI-compatible endpoint for the summarizer.",
    )
    parser.add_argument(
        "--summarizer-endpoint-model",
        default=None,
        help="Served summarizer name; required with --summarizer-endpoint.",
    )
    parser.add_argument(
        "--summarizer-endpoint-thinking-kwarg",
        choices=("thinking", "enable_thinking"),
        default="enable_thinking",
    )
    parser.add_argument(
        "--summarizer-endpoint-max-concurrency",
        type=int,
        default=0,
        help="Separate summarizer request cap; 0 inherits --max-concurrency.",
    )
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
    prompts = load_prompt_set(args.prompt_set)

    print(
        f"RC problems={len(problems)} prompt_set={args.prompt_set} "
        f"rounds={args.rounds} model={args.model} tp={args.tp}",
        flush=True,
    )
    roles = {
        "actor": RoleConfig(
            args.actor_temperature,
            args.actor_top_p,
            args.actor_max_tokens,
            parse_thinking(args.actor_thinking),
        ),
        "summarizer": RoleConfig(
            args.summary_temperature,
            args.summary_top_p,
            args.summary_max_tokens,
            parse_thinking(args.summary_thinking),
        ),
    }
    if args.summarizer_endpoint and not args.endpoint:
        raise ValueError("--summarizer-endpoint requires an actor --endpoint")
    if args.endpoint:
        endpoint_mode = (
            "role-specific endpoints"
            if args.summarizer_endpoint
            else "shared endpoint"
        )
        print(f"[{time.strftime('%H:%M:%S')}] connecting to {endpoint_mode}", flush=True)
        engine = None
        if args.summarizer_endpoint:
            actor_generator = EndpointModelGenerator(
                args.endpoint,
                args.endpoint_model or args.model,
                {"actor": roles["actor"]},
                reasoning_efforts={"actor": args.actor_reasoning_effort},
                thinking_kwarg=args.endpoint_thinking_kwarg,
                max_concurrency=args.max_concurrency,
                retries=args.retries,
            )
            summary_generator = EndpointModelGenerator(
                args.summarizer_endpoint,
                args.summarizer_endpoint_model or args.model,
                {"summarizer": roles["summarizer"]},
                reasoning_efforts={"summarizer": args.summary_reasoning_effort},
                thinking_kwarg=args.summarizer_endpoint_thinking_kwarg,
                max_concurrency=(
                    args.summarizer_endpoint_max_concurrency
                    if args.summarizer_endpoint_max_concurrency > 0
                    else args.max_concurrency
                ),
                retries=args.retries,
            )
            generator = RoleRoutedGenerator({
                "actor": actor_generator,
                "summarizer": summary_generator,
            })
        else:
            generator = EndpointModelGenerator(
                args.endpoint,
                args.endpoint_model or args.model,
                roles,
                reasoning_efforts={
                    "actor": args.actor_reasoning_effort,
                    "summarizer": args.summary_reasoning_effort,
                },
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

    config = RCConfig(
        rounds=args.rounds,
        seed=args.seed,
        summarize_final=args.summarize_final,
        every_round_finals=args.every_round_finals,
        summary_require_think_close=args.summary_require_think_close,
        summary_attempts=args.summary_attempts,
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
                prompts=prompts,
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
