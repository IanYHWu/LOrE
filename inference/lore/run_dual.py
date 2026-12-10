"""CLI for the LOrE orchestration loop with a separate executor (E) model.

Same loop/format as ``inference.lore.run`` (orchestrator proposes ``<direction>``
blocks, executor executes each into a ``<summary>``, final-answer step writes the
solution), except the **executor (E)** is a separate model from the orchestrator/FA
policy. Use this to evaluate an RL-trained orchestrator against the frozen
executor it was trained with.

MR + FA always run on the policy engine; only the E fan-out routes to the E model.

Four ways to place the E model:

  (A) In-process, DISJOINT GPUs (default, fully local, one command)::

        python -m inference.lore.run_dual \
            --mr-model /path/to/lore-rl-policy --mr-gpus 0,1,2,3 --mr-tp 4 \
            --e-model  /path/to/lore-executor  --e-gpus  4,5,6,7 --e-tp  4 \
            --problems data/tcsbench.jsonl --out outputs/lore/traj.jsonl --max-layers 8 \
            --limit-mm-per-prompt '{"image":0,"video":0}'

      Each engine is pinned to its GPU set via ``CUDA_VISIBLE_DEVICES`` at
      construction (vLLM's engine-core subprocess reads it at spawn). The parent
      process only loads tokenizers (CPU), so it stays CUDA-clean between the two
      builds.

  (B) In-process, SHARED GPUs (co-resident, no CVD juggling)::

        ... --mr-gpus 0,1,2,3,4,5,6,7 --mr-tp 8 --mr-gpu-memory-utilization 0.45 \
            --e-gpus  0,1,2,3,4,5,6,7 --e-tp  8 --e-gpu-memory-utilization  0.45

      Both engines span all GPUs at ~45% VRAM each; they time-slice compute.

  (C) Served E on localhost (OpenAI-compatible vLLM server)::

        # first: CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve <E-model> --port 8000 ...
        python -m inference.lore.run_dual --mr-model ... --mr-gpus 0,1,2,3 \
            --e-endpoint http://127.0.0.1:8000 --e-endpoint-model <served-name> ...

      Uses ``inference.e_remote.ERemoteClient``. The server applies its own chat template.

  (D) HYBRID / load-balanced E — local engine + remote endpoint at once::

        python -m inference.lore.run_dual \
            --mr-model <RL-policy> --mr-gpus 0,1,2,3 --mr-tp 4 \
            --e-model  <E-model>   --e-gpus  4,5,6,7 --e-tp  4 \
            --e-endpoint http://<remote-E>/v1/chat/completions --e-endpoint-model <name> \
            --e-router-policy least_outstanding ...

      Give BOTH --e-model and --e-endpoint: E calls are load-balanced across the
      local E engine (gpus 4-7) AND the remote endpoint by a router (see
      e_backends.RouterEBackend). least_outstanding (default) self-tunes to each
      backend's real throughput — no weights to guess.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses as dc
import json
import os
import sys
import time
from pathlib import Path

from ..engine import AsyncVLLM, VLLMEngineConfig
from .orchestrator import InferenceConfig, SamplingCfg, Trajectory, run_batch


def parse_args(default_prompt_set: str = "lore") -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    # --- MR / policy engine (MR + FA steps) ---
    ap.add_argument("--mr-model", default=None,
                    help="HF repo id / local path for the MR/FA policy. Omit when "
                         "using --mr-endpoint.")
    ap.add_argument("--mr-endpoint", default=None,
                    help="OpenAI chat-completions server for MR/FA. The server "
                         "applies its own chat template; useful for DeepSeek-V4.")
    ap.add_argument("--mr-endpoint-model", default=None,
                    help="Served model name for --mr-endpoint.")
    ap.add_argument("--mr-endpoint-reasoning-effort", default="high")
    ap.add_argument("--mr-endpoint-thinking", action="store_true", default=False,
                    help="Pass thinking=true in chat_template_kwargs (DeepSeek-V4).")
    ap.add_argument("--mr-endpoint-timeout-s", type=float, default=21600.0)
    ap.add_argument("--mr-endpoint-api", choices=("chat", "completions"), default="chat",
                    help="completions: the endpoint serves the SAME checkpoint; render "
                         "prompts locally with --mr-tokenizer (or --mr-model's) and "
                         "send raw text to /v1/completions, byte-identical to the "
                         "in-process engine. With no --e-model/--e-endpoint, E uses "
                         "this endpoint too (one pooled server for all roles).")
    ap.add_argument("--mr-tokenizer", default=None)
    ap.add_argument("--mr-tp", type=int, default=4)
    ap.add_argument("--mr-gpus", default=None,
                    help="CUDA_VISIBLE_DEVICES for the MR engine, e.g. '0,1,2,3'. "
                         "Omit to inherit the process's current visibility.")
    ap.add_argument("--mr-max-model-len", type=int, default=None)
    ap.add_argument("--mr-gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--mr-dtype", default="auto")
    ap.add_argument("--mr-speculative-k", type=int, default=0,
                    help="Use the MR/FA model's bundled Qwen3.5 MTP head to "
                         "draft k tokens per step. 0 disables speculative "
                         "decoding. Stock Qwen3.5 models support k=1.")

    # --- E / executor engine (E steps) ---
    ap.add_argument("--e-model", default=None,
                    help="HF repo id / local path for the E executor (in-process). "
                         "Mutually exclusive with --e-endpoint.")
    ap.add_argument("--e-tokenizer", default=None)
    ap.add_argument("--e-tp", type=int, default=4)
    ap.add_argument("--e-gpus", default=None,
                    help="CUDA_VISIBLE_DEVICES for the E engine, e.g. '4,5,6,7'.")
    ap.add_argument("--e-max-model-len", type=int, default=None)
    ap.add_argument("--e-gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--e-dtype", default="auto")
    ap.add_argument("--e-speculative-k", type=int, default=0,
                    help="Serve the E engine with its MTP head as a speculative "
                         "drafter, drafting k tokens per step. 0 disables. "
                         "Requires the E checkpoint to carry mtp.* tensors "
                         "(MR_e_rl_9B_v1 does; the v4 midtrain export does NOT, "
                         "having dropped the head). k=3 is where the head was "
                         "trained; vLLM rejects min_p while this is on.")
    # served-E fallback (path C)
    ap.add_argument("--e-endpoint", default=None,
                    help="OpenAI /v1/chat/completions endpoint for E (served). Give "
                         "TOGETHER with --e-model to LOAD-BALANCE E across local + "
                         "served via a router. Reuses ERemoteClient.")
    ap.add_argument("--e-endpoint-model", default=None,
                    help="Model name the served E expects in the request body.")
    ap.add_argument("--e-endpoint-max-concurrency", type=int, default=64)
    ap.add_argument("--e-endpoint-timeout-s", type=float, default=1800.0)
    ap.add_argument("--e-endpoint-reasoning-effort", default=None,
                    help="Optional reasoning_effort field for the served E model.")
    ap.add_argument("--e-endpoint-thinking", action="store_true", default=False,
                    help="Explicitly pass thinking=true to the E server's chat template.")
    ap.add_argument("--e-endpoint-thinking-kwarg", default="thinking",
                    choices=("thinking", "enable_thinking"),
                    help="Chat-template keyword used by --e-endpoint-thinking.")
    ap.add_argument("--e-endpoint-context-limit", type=int, default=0,
                    help="Served E context window. When positive, tokenize each "
                         "request and clamp max_tokens to the remaining context.")
    ap.add_argument("--frozen-role", choices=("mr", "fa"), default=None,
                    help="Serve this ONE policy role (MR or FA) from --e-endpoint "
                         "instead of the policy, with that role's own token budget: "
                         "how a v5 role-ablation checkpoint (FROZEN_ROLES) was trained.")
    # E router (only used when BOTH --e-model and --e-endpoint are given)
    ap.add_argument("--e-router-policy", default="least_outstanding",
                    choices=("least_outstanding", "weighted", "round_robin"),
                    help="How to balance E across the local engine + served endpoint. "
                         "least_outstanding (default) self-balances by in-flight count.")
    ap.add_argument("--e-router-weights", default=None,
                    help="Comma weights for --e-router-policy weighted, order "
                         "local,remote (e.g. '4,8' ~ GPU counts).")

    # --- shared engine knobs (apply to BOTH engines; Qwen3.5 hybrid-KV plumbing,
    #     mirrors inference.lore.run) ---
    ap.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="Shortcut: set BOTH --mr/--e-gpu-memory-utilization.")
    ap.add_argument("--kv-cache-dtype", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prefix-caching", dest="prefix_caching",
                    action="store_false", default=True)
    ap.add_argument("--enforce-eager", action="store_true", default=False)
    ap.add_argument("--mamba-cache-mode", default=None)
    ap.add_argument("--mamba-block-size", type=int, default=-1)
    ap.add_argument("--disable-hybrid-kv-cache", action="store_true", default=False)
    ap.add_argument("--prompt-set", choices=("lore", "base"), default=default_prompt_set,
                    help="Prompt rendering for orchestrator & final answer: 'lore' for "
                         "midtrained/RL models, 'base' for untrained base models (Appendix I.1).")
    ap.add_argument("--e-prompt-set", choices=("same", "lore", "base"), default="same",
                    help="Prompt layer for the executor role (default: same as --prompt-set).")
    ap.add_argument("--language-model-only", action="store_true", default=False,
                    help="Skip the vision tower on a Qwen3.5 condgen checkpoint. "
                         "SFT trains and saves only the text tower, so vLLM "
                         "otherwise aborts with 'weights were not initialized "
                         "from checkpoint: visual.*'. Mirrors `vllm serve "
                         "--language-model-only`, which training/scripts/serve_executor.sh already "
                         "passes for the same reason.")
    ap.add_argument("--limit-mm-per-prompt", default=None,
                    help="JSON dict capping multimodal inputs, e.g. "
                         "'{\"image\":0,\"video\":0}'. Needed to serve the _condgen "
                         "Qwen3.5 variant text-only. Applied to BOTH engines.")
    ap.add_argument("--max-num-seqs", type=int, default=0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=0)

    # --- loop config (identical to inference.lore.run) ---
    ap.add_argument("--max-layers", type=int, default=8,
                    help="Max MR/E layers before forcing the final-answer step.")
    ap.add_argument("--max-directions-per-layer", type=int, default=0)
    ap.add_argument("--final-eval-layers", default=None)
    ap.add_argument("--no-force-final-on-cap", dest="force_final_on_cap",
                    action="store_false", default=True)
    ap.add_argument("--no-final-answer", dest="emit_final_answer",
                    action="store_false", default=True)
    ap.add_argument("--fa-suffix", default="",
                    help="Instruction appended to the FA turn ONLY (final-answer "
                         "trigger), never to MR/E. Use for answer-benches to "
                         "request a \\boxed{} final answer without leaking a box "
                         "instruction into the problem text (which collapses E).")
    ap.add_argument("--n-samples-per-problem", type=int, default=1)
    ap.add_argument("--max-concurrency", type=int, default=None)
    ap.add_argument("--max-exploration-wall-s", type=float, default=0,
                    help="Optional per-trajectory MR/E walltime cap; on expiry, "
                         "run FA from the last complete frontier. Zero disables it.")

    # --- per-role sampling (default temp 1.0/1.0 — 0.6 degenerates E into loops) ---
    ap.add_argument("--mr-temperature", type=float, default=1.0)
    ap.add_argument("--mr-top-p", type=float, default=1.0)
    ap.add_argument("--mr-max-tokens", type=int, default=32768)
    ap.add_argument("--e-temperature", type=float, default=1.0)
    ap.add_argument("--e-top-p", type=float, default=1.0)
    ap.add_argument("--e-max-tokens", type=int, default=92160)
    ap.add_argument("--final-temperature", type=float, default=1.0)
    ap.add_argument("--final-top-p", type=float, default=1.0)
    ap.add_argument("--final-max-tokens", type=int, default=49152)

    # --- extend / resume an existing rollout to a deeper max_layers ---
    ap.add_argument("--resume-from", default=None,
                    help="Path to an EXISTING rollout JSONL to EXTEND. Reconstructs "
                         "each record's frontier from its saved steps and CONTINUES "
                         "generation (MR+E) for non-terminated samples up to "
                         "--new-max-layers, then re-runs FA at the new depth. "
                         "Terminated / degenerate samples are copied through "
                         "unchanged. Mutually exclusive with --problems.")
    ap.add_argument("--new-max-layers", type=int, default=None,
                    help="With --resume-from: the NEW (deeper) max layer count to "
                         "extend to, e.g. 16. Should be > the original run's max. "
                         "Defaults to --max-layers if unset.")
    ap.add_argument("--extend-reasons", default="max_layers",
                    help="With --resume-from: comma-sep termination_reasons to "
                         "CONTINUE (default: max_layers). Records with any other "
                         "reason (terminated / no_summary / mr_truncated) are copied "
                         "through unchanged.")

    # --- I/O (identical to inference.lore.run) ---
    ap.add_argument("--problems", default=None,
                    help="JSONL of problems for a FRESH eval (each line needs "
                         "'problem'). Omit when using --resume-from.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-keep-raw", dest="keep_raw", action="store_false", default=True)
    ap.add_argument("--resume", action="store_true", default=False)

    args = ap.parse_args()
    if bool(args.mr_model) == bool(args.mr_endpoint):
        ap.error("provide exactly one of --mr-model or --mr-endpoint")
    if args.mr_endpoint and not args.mr_endpoint_model:
        ap.error("--mr-endpoint requires --mr-endpoint-model")
    if not args.problems and not args.resume_from:
        ap.error("provide --problems (fresh eval) OR --resume-from (extend an "
                 "existing rollout).")
    if args.problems and args.resume_from:
        ap.error("--problems and --resume-from are mutually exclusive.")
    if not args.e_model and not args.e_endpoint and not args.mr_endpoint:
        ap.error("provide --e-model (in-process) and/or --e-endpoint (served)")
    if args.e_endpoint and not args.e_endpoint_model:
        ap.error("--e-endpoint requires --e-endpoint-model.")
    if args.frozen_role and (not args.e_endpoint or args.mr_endpoint):
        ap.error("--frozen-role serves the frozen role from --e-endpoint and the "
                 "other from the local --mr-model.")
    if args.gpu_memory_utilization is not None:
        args.mr_gpu_memory_utilization = args.gpu_memory_utilization
        args.e_gpu_memory_utilization = args.gpu_memory_utilization
    return args


# --- problem I/O + serialization: reuse inference.lore.run's helpers verbatim ---
from .run import _iter_problems, _existing_keys, _traj_to_json  # noqa: E402


def _extra_engine_kwargs(args, *, spec_k: int = 0,
                         spec_method: str = "qwen3_5_mtp") -> dict:
    kw: dict = {}
    if spec_k and spec_k > 0:
        # The drafter reads mtp.* from the SAME checkpoint dir and resolves
        # embed_tokens / lm_head from it too, so no separate draft model.
        kw["speculative_config"] = {"method": spec_method,
                                    "num_speculative_tokens": spec_k}
    if args.disable_hybrid_kv_cache:
        kw["disable_hybrid_kv_cache_manager"] = True
    if args.language_model_only:
        kw["language_model_only"] = True
    if args.limit_mm_per_prompt:
        kw["limit_mm_per_prompt"] = json.loads(args.limit_mm_per_prompt)
    if args.max_num_seqs and args.max_num_seqs > 0:
        kw["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens and args.max_num_batched_tokens > 0:
        kw["max_num_batched_tokens"] = args.max_num_batched_tokens
    return kw


def _build_engine(*, model, tokenizer, tp, gpus, max_model_len, gpu_mem_util,
                  dtype, args, label, spec_k: int = 0,
                  spec_method: str = "qwen3_5_mtp") -> AsyncVLLM:
    """Construct one AsyncVLLM, pinned to ``gpus`` via CUDA_VISIBLE_DEVICES.

    vLLM's engine-core subprocess reads CUDA_VISIBLE_DEVICES at spawn, so setting
    it here (while the parent is still CUDA-clean — only tokenizers loaded so far)
    places this engine on a disjoint GPU set from any sibling. We restore the env
    afterward so it doesn't leak into the next build.
    """
    mamba_cache_mode = None if (args.mamba_cache_mode in (None, "none", "")) else args.mamba_cache_mode
    mamba_block_size = None if args.mamba_block_size < 0 else args.mamba_block_size
    cfg = VLLMEngineConfig(
        model=model,
        tokenizer=tokenizer,
        tensor_parallel_size=tp,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
        dtype=dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        seed=args.seed,
        enable_prefix_caching=args.prefix_caching,
        enforce_eager=args.enforce_eager,
        mamba_cache_mode=mamba_cache_mode,
        mamba_block_size=mamba_block_size,
        extra_engine_kwargs=_extra_engine_kwargs(
            args, spec_k=spec_k, spec_method=spec_method),
    )
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    print(f"[{time.strftime('%H:%M:%S')}] launching {label} engine "
          f"({model}) tp={tp} gpus={gpus or prev or 'all'} ...", flush=True)
    try:
        eng = AsyncVLLM(cfg)
    finally:
        if gpus:
            if prev is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev
    print(f"[{time.strftime('%H:%M:%S')}] {label} engine ready.", flush=True)
    return eng


async def _amain(default_prompt_set: str = "lore") -> int:
    args = parse_args(default_prompt_set)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    problems: list[dict] = []
    seen_keys: set[tuple[object, int]] = set()
    if args.problems:
        problems = _iter_problems(args.problems)
        if args.limit and args.limit > 0:
            problems = problems[: args.limit]
        if args.resume:
            seen = _existing_keys(out_path)
            seen_keys = seen
            n_samples = args.n_samples_per_problem
            if seen:
                before = len(problems)

                def _all_done(p):
                    pid = p.get("id") or p.get("row_id") or p.get("problem_id")
                    return all((pid, si) in seen for si in range(n_samples))

                problems = [p for p in problems if not _all_done(p)]
                print(f"[resume] skipping {before - len(problems)} done "
                      f"({len(problems)} remaining)", flush=True)

    # When extending an existing rollout, the loop's cap is --new-max-layers.
    eff_max_layers = args.new_max_layers if (args.resume_from and args.new_max_layers) \
        else args.max_layers

    final_eval_layers = None
    if args.final_eval_layers:
        final_eval_layers = tuple(int(x) for x in args.final_eval_layers.split(",") if x.strip())

    mr_label = args.mr_model or f"{args.mr_endpoint} ({args.mr_endpoint_model})"
    e_label = args.e_model or args.e_endpoint or ("same MR endpoint" if args.mr_endpoint else None)
    if args.resume_from:
        print(f"extend: {args.resume_from} -> {eff_max_layers} layers | "
              f"MR: {mr_label} | E: {e_label}", flush=True)
    else:
        print(f"problems: {len(problems)} | MR: {mr_label} | "
              f"E: {e_label} | max_layers: {args.max_layers}", flush=True)

    # --- MR/FA policy engine (built first, on --mr-gpus) ---
    if args.mr_endpoint and args.mr_endpoint_api == "completions":
        from ..completion_endpoint import CompletionEndpointEngine
        if not args.mr_tokenizer:
            raise SystemExit("--mr-endpoint-api completions needs --mr-tokenizer")
        mr_engine = CompletionEndpointEngine(
            args.mr_endpoint, args.mr_endpoint_model, args.mr_tokenizer,
            timeout_s=args.mr_endpoint_timeout_s)
        print(f"[MR] completions endpoint ready: {mr_engine.url} "
              f"(local template: {args.mr_tokenizer})", flush=True)
    elif args.mr_endpoint:
        from ..chat_endpoint import ChatEndpointEngine
        mr_engine = ChatEndpointEngine(
            args.mr_endpoint, args.mr_endpoint_model,
            reasoning_effort=args.mr_endpoint_reasoning_effort,
            thinking=args.mr_endpoint_thinking,
            timeout_s=args.mr_endpoint_timeout_s,
        )
        print(f"[MR] chat endpoint ready: {args.mr_endpoint}", flush=True)
    else:
        mr_engine = _build_engine(
            model=args.mr_model, tokenizer=args.mr_tokenizer, tp=args.mr_tp,
            gpus=args.mr_gpus, max_model_len=args.mr_max_model_len,
            gpu_mem_util=args.mr_gpu_memory_utilization, dtype=args.mr_dtype,
            args=args, label="MR", spec_k=args.mr_speculative_k,
            spec_method="qwen3_5_mtp")

    # --- E executor: a local in-process engine and/or a served endpoint; when
    #     BOTH are present a router load-balances E across them (MR/FA stay on
    #     the policy engine). ---
    from .e_backends import LocalEBackend, RemoteEBackend, RemoteRoleEngine, RouterEBackend
    e_engine = None
    e_remote = None
    backends = []
    if args.e_model:
        e_engine = _build_engine(
            model=args.e_model, tokenizer=args.e_tokenizer, tp=args.e_tp,
            gpus=args.e_gpus, max_model_len=args.e_max_model_len,
            gpu_mem_util=args.e_gpu_memory_utilization, dtype=args.e_dtype,
            args=args, label="E", spec_k=args.e_speculative_k)
        backends.append(LocalEBackend(e_engine, label=f"local[{args.e_gpus or 'gpu'}]"))
    if args.e_endpoint:
        from ..e_remote import ERemoteClient
        e_remote = ERemoteClient(
            endpoint_url=args.e_endpoint, model=args.e_endpoint_model,
            temperature=args.e_temperature, top_p=args.e_top_p,
            max_tokens=args.e_max_tokens,
            max_concurrency=args.e_endpoint_max_concurrency,
            timeout_s=args.e_endpoint_timeout_s,
            reasoning_effort=args.e_endpoint_reasoning_effort,
            thinking=(True if args.e_endpoint_thinking else None),
            thinking_kwarg=args.e_endpoint_thinking_kwarg,
            context_limit=args.e_endpoint_context_limit,
        )
        backends.append(RemoteEBackend(e_remote, label="remote"))
        print(f"[e_remote] served E at {args.e_endpoint} model={args.e_endpoint_model}", flush=True)
    if not backends and args.mr_endpoint:
        # Same served base model in all three roles: one server, one connection
        # pool, and the same reasoning/public-answer reconstruction for E.
        backends.append(LocalEBackend(mr_engine, label="MR endpoint"))

    if len(backends) == 1:
        e_backend = backends[0]
    else:
        weights = ([int(x) for x in args.e_router_weights.split(",") if x.strip()]
                   if args.e_router_weights else None)
        e_backend = RouterEBackend(backends, policy=args.e_router_policy, weights=weights)
        print(f"[e_router] {len(backends)} backends policy={args.e_router_policy} "
              f"weights={weights} labels={[b.label for b in backends]}", flush=True)

    # --- role ablation: the frozen role goes to the served E model on its own
    #     client (its own connection pool and concurrency cap, as training's frozen
    #     turns shared the E fleet but not a request queue with E). ---
    fa_engine = None
    if args.frozen_role:
        from ..e_remote import ERemoteClient
        role_engine = RemoteRoleEngine(ERemoteClient(
            endpoint_url=args.e_endpoint, model=args.e_endpoint_model,
            temperature=1.0, top_p=1.0, max_tokens=args.e_max_tokens,
            max_concurrency=args.e_endpoint_max_concurrency,
            timeout_s=args.e_endpoint_timeout_s,
        ), label=f"frozen-{args.frozen_role}")
        if args.frozen_role == "fa":
            fa_engine = role_engine
            if args.final_temperature != 1.0 or args.final_top_p != 1.0:
                raise SystemExit("--frozen-role fa samples at temperature/top_p 1.0")
        else:
            fa_engine, mr_engine = mr_engine, role_engine
            if args.mr_temperature != 1.0 or args.mr_top_p != 1.0:
                raise SystemExit("--frozen-role mr samples at temperature/top_p 1.0")
        print(f"[frozen-role] {args.frozen_role.upper()} from {args.e_endpoint} "
              f"({args.e_endpoint_model}); the other role from {args.mr_model}", flush=True)

    if args.prompt_set == "base":
        from . import prompts_base as prompt_mod
    else:
        from . import prompts as prompt_mod
    if args.e_prompt_set == "same":
        e_prompt_mod = prompt_mod
    elif args.e_prompt_set == "base":
        from . import prompts_base as e_prompt_mod
    else:
        from . import prompts as e_prompt_mod
    print(f"[prompts] MR/FA={prompt_mod.__name__}  E={e_prompt_mod.__name__}", flush=True)

    inf_cfg = InferenceConfig(
        prompts=prompt_mod,
        e_prompts=e_prompt_mod,
        max_layers=eff_max_layers,
        max_directions_per_layer=args.max_directions_per_layer,
        force_final_on_cap=args.force_final_on_cap,
        emit_final_answer=args.emit_final_answer,
        fa_suffix=args.fa_suffix,
        final_eval_layers=final_eval_layers,
        n_samples_per_problem=args.n_samples_per_problem,
        max_concurrency=args.max_concurrency,
        max_exploration_wall_s=args.max_exploration_wall_s,
        seed=args.seed,
        keep_raw=args.keep_raw,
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
        ans_preview = (ans or "").strip().replace("\n", " ")[:80]
        print(f"[{done}/{total}] pid={traj.problem_id}/s{traj.sample_idx} "
              f"layers={traj.n_layers_completed} finals={len(traj.finals)} "
              f"term={traj.termination_reason} t={traj.wall_time_s:.1f}s | {ans_preview}",
              flush=True)

    n_written = 0
    t_start = time.perf_counter()
    try:
        with out_path.open("a") as fout:
            if args.resume_from:
                from .orchestrator import run_extend_batch
                reasons = {r.strip() for r in args.extend_reasons.split(",") if r.strip()}
                rows = [json.loads(ln) for ln in open(args.resume_from) if ln.strip()]
                if args.limit and args.limit > 0:
                    rows = rows[: args.limit]
                seen = _existing_keys(out_path) if args.resume else set()
                cont, passthru, done_already = [], [], 0
                for r in rows:
                    key = (r.get("problem_id"), int(r.get("sample_idx", 0)))
                    if key in seen:
                        done_already += 1
                        continue
                    (cont if r.get("termination_reason") in reasons else passthru).append(r)
                print(f"[extend] {len(rows)} rows | continue {len(cont)} -> {eff_max_layers} "
                      f"layers | passthrough {len(passthru)} | already-done {done_already} | "
                      f"reasons={sorted(reasons)}", flush=True)
                # Copy passthrough (terminated / degenerate) records through unchanged.
                for r in passthru:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    n_written += 1
                fout.flush()
                # Continue the rest through the MR/E/FA loop up to the new depth.
                async for traj in run_extend_batch(mr_engine, cont, inf_cfg,
                                                   on_progress=on_progress, e_backend=e_backend,
                                                   fa_engine=fa_engine):
                    fout.write(json.dumps(_traj_to_json(traj), ensure_ascii=False) + "\n")
                    fout.flush()
                    n_written += 1
            else:
                async for traj in run_batch(mr_engine, problems, inf_cfg,
                                            on_progress=on_progress, e_backend=e_backend,
                                            skip_keys=seen_keys, fa_engine=fa_engine):
                    fout.write(json.dumps(_traj_to_json(traj), ensure_ascii=False) + "\n")
                    fout.flush()
                    n_written += 1
    finally:
        elapsed = time.perf_counter() - t_start
        print(f"\nwrote {n_written} trajectories to {out_path} in {elapsed:.1f}s "
              f"({n_written / max(elapsed, 1e-9):.2f}/s)", flush=True)
        if isinstance(e_backend, RouterEBackend):
            print(f"[e_router] final dispatch: {e_backend.stats()}", flush=True)
        if e_remote is not None:
            await e_remote.close()
        if e_engine is not None:
            await e_engine.shutdown()
        await mr_engine.shutdown()
        if fa_engine is not None:
            await fa_engine.shutdown()
    return 0


def main(default_prompt_set: str = "lore") -> None:
    sys.exit(asyncio.run(_amain(default_prompt_set)))


if __name__ == "__main__":
    main()
