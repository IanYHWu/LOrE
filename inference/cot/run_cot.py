"""Single-shot chain-of-thought (CoT) baseline runner using AsyncVLLM.

Emits the same rollout JSONL schema as LOrE (`finals["0"]`), so the exact same
evaluation judges in `inference/judges/` grade both CoT and LOrE arms identically.

Example:
    python -m inference.cot.run_cot \\
        --model Qwen/Qwen3.5-9B \\
        --problems data/tcsbench.jsonl \\
        --out outputs/cot_tcsbench.jsonl \\
        --tp 1 --dp 8 --n-samples-per-problem 3 \\
        --temperature 1.0 --top-p 0.95 --max-tokens 90000 \\
        --max-model-len 131072 --resume
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from inference.engine import AsyncVLLM, VLLMEngineConfig, default_sampling
from inference.lore.parsers import split_think


def _load_problems(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "problem" not in r:
                raise ValueError(f"Row missing 'problem' key: {r}")
            rows.append(r)
    return rows


def _existing_keys(out_path: Path) -> set[tuple[str, int]]:
    if not out_path.exists():
        return set()
    keys: set[tuple[str, int]] = set()
    with out_path.open("rb+") as fh:
        while True:
            pos = fh.tell()
            line = fh.readline()
            if not line:
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                if not line.endswith(b"\n"):
                    fh.truncate(pos)
                    break
                raise ValueError(f"Corrupt JSONL line at byte {pos}: {out_path}") from exc
            keys.add((str(rec.get("problem_id")), int(rec.get("sample_idx", 0))))
    return keys


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id or local checkpoint path.")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--problems", required=True, help="Input JSONL with 'problem' and 'problem_id'.")
    ap.add_argument("--out", required=True, help="Output rollout JSONL path.")
    ap.add_argument("--n-samples-per-problem", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--prompt-suffix", default="", help="Optional suffix appended to each prompt (e.g., boxed instruction).")

    # Sampling
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=90000)
    ap.add_argument("--seed", type=int, default=0)

    # Engine / MTP
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--language-model-only", action="store_true", default=False)
    ap.add_argument("--enforce-eager", action="store_true", default=False)
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument(
        "--speculative-config",
        type=json.loads,
        default=None,
        help='Optional JSON forwarded to vLLM speculative_config (e.g. \'{"method":"qwen3_5_mtp","num_speculative_tokens":1}\').',
    )
    return ap.parse_args()


async def _amain() -> int:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    problems = _load_problems(Path(args.problems))
    if args.limit and args.limit > 0:
        problems = problems[: args.limit]
    seen = _existing_keys(out_path) if args.resume else set()

    jobs = []
    for idx, row in enumerate(problems):
        pid = str(row.get("problem_id") or row.get("id") or row.get("row_id") or idx)
        for sample_idx in range(args.n_samples_per_problem):
            if (pid, sample_idx) not in seen:
                jobs.append((pid, sample_idx, row))

    print(f"[cot] model={args.model} pending={len(jobs)} (skipped={len(seen)})", flush=True)
    if not jobs:
        return 0

    extra_kwargs: dict = {}
    if args.dp and args.dp > 1:
        extra_kwargs["data_parallel_size"] = args.dp
    if args.language_model_only:
        extra_kwargs["language_model_only"] = True
    if args.speculative_config is not None:
        extra_kwargs["speculative_config"] = args.speculative_config

    engine = AsyncVLLM(
        VLLMEngineConfig(
            model=args.model,
            tokenizer=args.tokenizer,
            tensor_parallel_size=args.tp,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            kv_cache_dtype=args.kv_cache_dtype,
            seed=args.seed,
            enforce_eager=args.enforce_eager,
            mamba_cache_mode=None,
            mamba_block_size=None,
            extra_engine_kwargs=extra_kwargs,
        )
    )

    sem = asyncio.Semaphore(args.max_concurrency)
    write_lock = asyncio.Lock()
    t_start = time.perf_counter()
    completed = 0

    async def run_one(pid: str, sample_idx: int, row: dict) -> None:
        nonlocal completed
        problem = str(row["problem"])
        user_text = f"{problem}\n\n{args.prompt_suffix}" if args.prompt_suffix else problem
        prompt = engine.format_chat([{"role": "user", "content": user_text}])
        params = default_sampling(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=args.seed + sample_idx * 100003,
        )
        t0 = time.perf_counter()
        async with sem:
            raw = await engine.generate(prompt, params)
        wall_s = time.perf_counter() - t0
        _, answer = split_think(raw)
        rec = {
            "problem_id": pid,
            "sample_idx": sample_idx,
            "problem": problem,
            "termination_reason": "terminated" if "</think>" in raw else "truncated",
            "n_layers_completed": 0,
            "wall_time_s": wall_s,
            "finals": {
                "0": {
                    "num_layers_used": 0,
                    "final_raw": raw,
                    "final_answer": (answer or "").strip(),
                    "wall_time_s": wall_s,
                }
            },
        }
        async with write_lock:
            with out_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed += 1
            print(f"[{completed}/{len(jobs)}] pid={pid}/s{sample_idx} term={rec['termination_reason']} t={wall_s:.1f}s", flush=True)

    try:
        await asyncio.gather(*(run_one(pid, si, row) for pid, si, row in jobs))
    finally:
        await engine.shutdown()
    print(f"[cot] wrote {completed} trajectories to {out_path} in {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


def main() -> None:
    sys.exit(asyncio.run(_amain()))


if __name__ == "__main__":
    main()
