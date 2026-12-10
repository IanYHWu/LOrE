"""CLI for the single-model LOrE orchestration loop.

Reads a JSONL of problems (each line needs a ``"problem"`` field; ``id`` /
``row_id`` / ``problem_id`` are preserved), spins up one shared ``AsyncVLLM``
engine, and runs all (problem, sample) jobs concurrently. Trajectories stream to
the output JSONL as they finish.

Usage::

    python -m inference.lore.run \\
        --model /path/to/lore-checkpoint \\
        --problems data/tcsbench.jsonl \\
        --out      outputs/lore/tcsbench.jsonl \\
        --max-layers 6 \\
        --tp 8 \\
        --max-model-len 131072 \\
        --max-concurrency 128

Use ``--prompt-set base`` to evaluate an untrained base model with the
explicit-instruction prompts (Appendix I.1).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses as dc
import json
import sys
import time
from pathlib import Path

from ..engine import AsyncVLLM, VLLMEngineConfig
from .orchestrator import InferenceConfig, SamplingCfg, Trajectory, run_batch


def parse_args(default_prompt_set: str = "lore") -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Model / engine
    ap.add_argument("--model", required=True,
                    help="HF repo id or local path for the SFT checkpoint.")
    ap.add_argument("--tokenizer", default=None,
                    help="Override tokenizer path (default = --model).")
    ap.add_argument("--tp", type=int, default=1, help="Tensor parallel size.")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prefix-caching", dest="prefix_caching",
                    action="store_false", default=True)
    ap.add_argument("--enforce-eager", action="store_true", default=False)
    # Qwen3.5 is a hybrid (linear-attn + full-attn) model. The shared engine.py
    # FORCES mamba_cache_mode="align" / mamba_block_size=1024, which makes vLLM's
    # KV-cache page-size unification fail. `vllm serve` (the known-working recipe)
    # leaves these UNSET so vLLM auto-picks an aligned value — replicate that by
    # defaulting both to None here (passing "" / -1 to clear the engine default).
    ap.add_argument("--mamba-cache-mode", default=None,
                    help="vLLM mamba_cache_mode (default: vLLM auto). 'none' to clear.")
    ap.add_argument("--mamba-block-size", type=int, default=-1,
                    help="vLLM mamba_block_size (-1 = vLLM auto, the working default).")
    ap.add_argument("--disable-hybrid-kv-cache", action="store_true", default=False,
                    help="Disable vLLM's hybrid KV-cache manager (last-resort fallback).")
    ap.add_argument("--language-model-only", action="store_true", default=False,
                    help="Skip the vision tower on text-only Qwen3.5 SFT checkpoints.")
    ap.add_argument("--limit-mm-per-prompt", default=None,
                    help="JSON dict capping multimodal inputs, e.g. '{\"image\":0,\"video\":0}'. "
                         "Needed to serve the _condgen (Qwen3_5ForConditionalGeneration) variant "
                         "text-only — the only variant whose hybrid KV spec vLLM can unify.")
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="vLLM max_num_seqs (running-batch cap). 0 = vLLM default.")
    ap.add_argument("--max-num-batched-tokens", type=int, default=0,
                    help="vLLM max_num_batched_tokens (tokens per engine step). 0 = vLLM default.")
    ap.add_argument("--enable-log-stats", action="store_true", default=False,
                    help="Enable vLLM periodic stats (running/waiting reqs, KV usage, "
                         "preemptions) — off by default in this runner.")
    ap.add_argument("--speculative-config", default=None,
                    help="JSON dict forwarded to vLLM as speculative_config, e.g. "
                         "'{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":1}' to enable "
                         "the Qwen3.5 MTP head (the target checkpoint must carry the mtp.* weights "
                         "and mtp_num_hidden_layers>0).")
    ap.add_argument("--prompt-set", choices=("lore", "base"),
                    default=default_prompt_set,
                    help="Prompt rendering used for all three roles: 'lore' for midtrained/RL "
                         "checkpoints, 'base' for untrained base models (Appendix I.1).")

    # Loop config
    ap.add_argument("--max-layers", type=int, default=6,
                    help="Max MR/E layers before forcing the final-answer step.")
    ap.add_argument("--max-directions-per-layer", type=int, default=0,
                    help="Cap how many proposed directions are executed per layer "
                         "(0 = all; faithful fan-out).")
    ap.add_argument("--final-eval-layers", default=None,
                    help="Comma-separated intermediate depths to ALSO solve at "
                         "(e.g. '2,4'); the full depth is always solved.")
    ap.add_argument("--no-force-final-on-cap", dest="force_final_on_cap",
                    action="store_false", default=True,
                    help="Do NOT run a final-answer step if max-layers is hit "
                         "without the model terminating.")
    ap.add_argument("--no-final-answer", dest="emit_final_answer",
                    action="store_false", default=True,
                    help="Collect exploration trajectories ONLY (no FA step); "
                         "force FA later at chosen depths from the saved frontier.")
    ap.add_argument("--fa-suffix", default="",
                    help="Instruction appended to the FA turn only, never to "
                         "MR/E. Use for answer benches that request a specific "
                         "final-answer format.")
    ap.add_argument("--n-samples-per-problem", type=int, default=1)
    ap.add_argument("--max-concurrency", type=int, default=None)

    # Sampling per role
    ap.add_argument("--mr-temperature", type=float, default=1.0)
    ap.add_argument("--mr-top-p", type=float, default=1.0)
    ap.add_argument("--mr-max-tokens", type=int, default=32768)
    ap.add_argument("--e-temperature", type=float, default=1.0)
    ap.add_argument("--e-top-p", type=float, default=1.0)
    ap.add_argument("--e-max-tokens", type=int, default=92160)
    ap.add_argument("--final-temperature", type=float, default=1.0)
    ap.add_argument("--final-top-p", type=float, default=1.0)
    ap.add_argument("--final-max-tokens", type=int, default=49152)

    # I/O
    ap.add_argument("--problems", required=True,
                    help="JSONL of problems. Each record needs 'problem' (str).")
    ap.add_argument("--out", required=True,
                    help="Output JSONL path. Trajectories appended as they finish.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process at most this many problems (0 = all).")
    ap.add_argument("--no-keep-raw", dest="keep_raw", action="store_false",
                    default=True, help="Drop full raw MR/E/FA outputs to save disk.")
    ap.add_argument("--resume", action="store_true", default=False,
                    help="Skip (problem, sample) pairs already present in --out.")
    return ap.parse_args()


def _iter_problems(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if "problem" not in r:
                raise ValueError(f"problem line missing 'problem' key: {r}")
            out.append(r)
    return out


def _existing_keys(out_path: Path) -> set[tuple]:
    if not out_path.exists():
        return set()
    keys: set[tuple] = set()
    with out_path.open("rb+") as fh:
        while True:
            start = fh.tell()
            line = fh.readline()
            if not line:
                break
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                if not line.endswith(b"\n"):
                    fh.truncate(start)  # interrupted append at EOF
                    break
                raise ValueError(f"corrupt rollout JSONL at byte {start}: {out_path}") from exc
            keys.add((r.get("problem_id"), int(r.get("sample_idx", 0))))
            if not line.endswith(b"\n"):
                fh.write(b"\n")
    return keys


def _traj_to_json(traj: Trajectory) -> dict:
    return {
        "problem_id": traj.problem_id,
        "sample_idx": traj.sample_idx,
        "problem": traj.problem,
        "termination_reason": traj.termination_reason,
        "n_layers_completed": traj.n_layers_completed,
        "wall_time_s": traj.wall_time_s,
        "terminate_rationale": traj.terminate_rationale,
        "frontier_text": traj.frontier_text,
        "finals": {str(k): dc.asdict(v) for k, v in sorted(traj.finals.items())},
        "steps": [dc.asdict(s) for s in traj.steps],
    }


async def _amain(default_prompt_set: str = "lore") -> int:
    args = parse_args(default_prompt_set)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    problems = _iter_problems(args.problems)
    if args.limit and args.limit > 0:
        problems = problems[: args.limit]

    seen = _existing_keys(out_path) if args.resume else set()
    pending = []
    skipped = 0
    for p in problems:
        pid = p.get("id") or p.get("row_id") or p.get("problem_id")
        indices = p.get("_sample_indices", range(args.n_samples_per_problem))
        if not isinstance(indices, (list, range)) or any(
            not isinstance(si, int) or isinstance(si, bool)
            or si < 0 or si >= args.n_samples_per_problem for si in indices
        ):
            raise ValueError(f"invalid _sample_indices for problem {pid}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"duplicate _sample_indices for problem {pid}")
        remaining = [si for si in indices if (pid, si) not in seen]
        skipped += len(indices) - len(remaining)
        if remaining:
            pending.append({**p, "_sample_indices": remaining})
    problems = pending
    if args.resume:
        print(f"[resume] skipping {skipped} completed samples "
              f"({sum(len(p['_sample_indices']) for p in problems)} remaining)",
              flush=True)

    final_eval_layers = None
    if args.final_eval_layers:
        final_eval_layers = tuple(
            int(x) for x in args.final_eval_layers.split(",") if x.strip())

    print(f"problems: {len(problems)} | model: {args.model} | "
          f"max_layers: {args.max_layers} | tp: {args.tp}", flush=True)

    extra_engine_kwargs = {}
    if args.disable_hybrid_kv_cache:
        extra_engine_kwargs["disable_hybrid_kv_cache_manager"] = True
    if args.language_model_only:
        extra_engine_kwargs["language_model_only"] = True
    if args.limit_mm_per_prompt:
        import json as _json
        extra_engine_kwargs["limit_mm_per_prompt"] = _json.loads(args.limit_mm_per_prompt)
    if args.max_num_seqs and args.max_num_seqs > 0:
        extra_engine_kwargs["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens and args.max_num_batched_tokens > 0:
        extra_engine_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.speculative_config:
        import json as _json
        extra_engine_kwargs["speculative_config"] = _json.loads(args.speculative_config)
    if args.enable_log_stats:
        extra_engine_kwargs["disable_log_stats"] = False
    # Default to vLLM's auto mamba settings (matches `vllm serve`); only override
    # the engine.py defaults when the user explicitly asks.
    mamba_cache_mode = None if (args.mamba_cache_mode in (None, "none", "")) else args.mamba_cache_mode
    mamba_block_size = None if args.mamba_block_size < 0 else args.mamba_block_size
    engine_cfg = VLLMEngineConfig(
        model=args.model,
        tokenizer=args.tokenizer,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        seed=args.seed,
        enable_prefix_caching=args.prefix_caching,
        enforce_eager=args.enforce_eager,
        mamba_cache_mode=mamba_cache_mode,
        mamba_block_size=mamba_block_size,
        extra_engine_kwargs=extra_engine_kwargs,
    )

    print(f"[{time.strftime('%H:%M:%S')}] launching engine ...", flush=True)
    engine = AsyncVLLM(engine_cfg)
    print(f"[{time.strftime('%H:%M:%S')}] engine ready.", flush=True)

    if args.prompt_set == "base":
        from inference.lore import prompts_base as prompt_mod
    else:
        from inference.lore import prompts as prompt_mod

    inf_cfg = InferenceConfig(
        max_layers=args.max_layers,
        max_directions_per_layer=args.max_directions_per_layer,
        force_final_on_cap=args.force_final_on_cap,
        emit_final_answer=args.emit_final_answer,
        final_eval_layers=final_eval_layers,
        n_samples_per_problem=args.n_samples_per_problem,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
        keep_raw=args.keep_raw,
        prompts=prompt_mod,
        fa_suffix=args.fa_suffix,
        mr_sampling=SamplingCfg(args.mr_temperature, args.mr_top_p,
                                args.mr_max_tokens),
        e_sampling=SamplingCfg(args.e_temperature, args.e_top_p,
                               args.e_max_tokens),
        final_sampling=SamplingCfg(args.final_temperature, args.final_top_p,
                                   args.final_max_tokens),
    )

    def on_progress(done: int, total: int, traj: Trajectory):
        deepest = max(traj.finals) if traj.finals else None
        ans = traj.finals[deepest].final_answer if deepest is not None else ""
        ans_preview = (ans or "").strip().replace("\n", " ")
        if len(ans_preview) > 80:
            ans_preview = ans_preview[:77] + "..."
        print(f"[{done}/{total}] pid={traj.problem_id}/s{traj.sample_idx} "
              f"layers={traj.n_layers_completed} finals={len(traj.finals)} "
              f"term={traj.termination_reason} t={traj.wall_time_s:.1f}s | {ans_preview}",
              flush=True)

    n_written = 0
    t_start = time.perf_counter()
    with out_path.open("a") as fout:
        async for traj in run_batch(engine, problems, inf_cfg, on_progress=on_progress):
            fout.write(json.dumps(_traj_to_json(traj), ensure_ascii=False) + "\n")
            fout.flush()
            n_written += 1

    elapsed = time.perf_counter() - t_start
    print(f"\nwrote {n_written} trajectories to {out_path} in {elapsed:.1f}s "
          f"({n_written / max(elapsed, 1e-9):.2f}/s)", flush=True)
    await engine.shutdown()
    return 0


def main(default_prompt_set: str = "lore") -> None:
    sys.exit(asyncio.run(_amain(default_prompt_set)))


if __name__ == "__main__":
    main()
