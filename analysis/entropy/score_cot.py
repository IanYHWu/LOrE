"""Teacher-force saved Qwen3.5 CoTs and save per-token entropy/surprisal.

This measures the *raw* T=1 full-vocabulary distribution at each state visited
by an existing rollout. It does not approximate entropy from top-K logprobs and
does not apply the original top-p sampling truncation. Run only on a GPU node.

Rollout exports store decoded text, not generated token IDs. We reproduce
the original chat prompt and re-tokenize the completion; this limitation is
recorded in every output's metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import (AutoConfig, AutoTokenizer,
                          Qwen3_5ForConditionalGeneration,
                          Qwen3_5MoeForConditionalGeneration)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--dataset", help="Optional dataset label overriding the Parquet parent path")
    selection = ap.add_mutually_exclusive_group(required=True)
    selection.add_argument("--id", help="Score one rollout ID")
    selection.add_argument("--ids-file", help="Newline-delimited rollout IDs to score in one model load")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--max-score-tokens", type=int, default=0,
                    help="For a short smoke test; 0 scores all selected phase tokens")
    ap.add_argument("--include-final", action="store_true",
                    help="Also score </think> and answer tokens; default is thinking only")
    ap.add_argument("--validate-chunks", action="store_true",
                    help="Compare streamed positions with a one-shot forward")
    ap.add_argument("--validate-tokens", type=int, default=128,
                    help="Number of initial scored tokens to check, default 128")
    ap.add_argument("--validation-mean-tolerance", type=float, default=0.03,
                    help="Maximum acceptable mean absolute NLL difference in nats")
    ap.add_argument("--validation-max-tolerance", type=float, default=0.5,
                    help="Maximum acceptable single-token NLL difference in nats")
    ap.add_argument("--local-files-only", action="store_true", default=False,
                    help="Only load model/tokenizer from local cache or path.")
    args = ap.parse_args()
    if (args.chunk_size < 1 or args.max_score_tokens < 0 or
            args.validate_tokens < 1 or args.validation_mean_tolerance < 0 or
            args.validation_max_tolerance < 0):
        ap.error("chunk-size/validate-tokens must be positive; caps/tolerances nonnegative")
    return args


def load_rows(paths: list[str], wanted_ids: list[str],
              dataset_override: str | None = None) -> list[dict]:
    index = {}
    for path in paths:
        table = pq.read_table(path, columns=["id", "run_id", "problem_id", "sample_idx",
                                             "generation_prompt", "full_cot",
                                             "termination_reason"])
        dataset = dataset_override or Path(path).parent.parent.name
        for row in table.to_pylist():
            if row["id"] in index:
                raise ValueError(f"duplicate rollout ID: {row['id']}")
            row["_dataset"] = dataset
            index[row["id"]] = row
    missing = [wanted_id for wanted_id in wanted_ids if wanted_id not in index]
    if missing:
        raise ValueError(f"missing rollout IDs: {missing}")
    return [index[wanted_id] for wanted_id in wanted_ids]


def token_metrics(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return exact full-vocab H, NLL, and top-1 probability in FP32."""
    x = logits.float()
    log_z = torch.logsumexp(x, dim=-1)
    p = torch.softmax(x, dim=-1)
    entropy = (log_z - (p * x).sum(dim=-1)).clamp_min_(0)
    target_logit = x.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    nll = log_z - target_logit
    top1 = (x.max(dim=-1).values - log_z).exp()
    return entropy, nll, top1


def output_path(args: argparse.Namespace, row: dict) -> Path:
    stem = hashlib.sha256(row["id"].encode()).hexdigest()[:20]
    return Path(args.out_dir) / f"{stem}.parquet"


def score_one(args: argparse.Namespace, row: dict, tok: AutoTokenizer,
              model: torch.nn.Module, started: float) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_path(args, row)
    if out_path.exists():
        print(f"already scored: {row['id']} -> {out_path}", flush=True)
        return

    messages = [{"role": "user", "content": row["generation_prompt"]}]
    prompt_text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    # The original vLLM path submitted the rendered string, so replay uses
    # its tokenization instead of apply_chat_template(tokenize=True).
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    direct = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=True,
    )
    direct_ids = direct["input_ids"] if hasattr(direct, "keys") else direct
    if hasattr(direct_ids, "tolist"):
        direct_ids = direct_ids.tolist()
    if direct_ids and isinstance(direct_ids[0], list):
        direct_ids = direct_ids[0]
    if prompt_ids != direct_ids:
        mismatch = next((i for i, (a, b) in enumerate(zip(prompt_ids, direct_ids))
                         if a != b), min(len(prompt_ids), len(direct_ids)))
        print(f"template tokenization differs from rendered-string tokenization: "
              f"len={len(direct_ids)} vs {len(prompt_ids)}, first mismatch={mismatch}; "
              f"using rendered-string path", flush=True)
    cot_ids = tok.encode(row["full_cot"] or "", add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("empty prompt token IDs")
    if not cot_ids:
        raise ValueError("empty completion")
    close_id = tok.convert_tokens_to_ids("</think>")
    close_positions = [i for i, value in enumerate(cot_ids) if value == close_id]
    think_len = close_positions[-1] if close_positions else len(cot_ids)
    target_len = len(cot_ids) if args.include_final else think_len
    score_len = min(target_len, args.max_score_tokens or target_len)
    print(f"id={row['id']} prompt_tokens={len(prompt_ids)} cot_tokens={len(cot_ids)} "
          f"think_tokens={think_len} score_tokens={score_len} close={bool(close_positions)}",
          flush=True)

    device = next(model.parameters()).device
    positions, entropies, nlls, top1s, token_ids = [], [], [], [], []
    first_streamed_nll = []
    validation = None
    t_score = time.perf_counter()
    with torch.inference_mode():
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(input_ids=prompt_tensor, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        carry_logits = out.logits[:, -1, :].detach()
        del out

        for start in range(0, score_len, args.chunk_size):
            end = min(score_len, start + args.chunk_size)
            target = torch.tensor([cot_ids[start:end]], dtype=torch.long, device=device)
            out = model(input_ids=target, past_key_values=cache,
                        use_cache=True, logits_to_keep=0)
            logits = torch.cat((carry_logits.unsqueeze(1), out.logits[:, :-1, :]), dim=1)
            entropy, nll, top1 = token_metrics(logits, target)
            if args.validate_chunks and len(first_streamed_nll) < args.validate_tokens:
                first_streamed_nll.extend(
                    nll[0, :args.validate_tokens - len(first_streamed_nll)].tolist())
            positions.extend(range(start, end))
            entropies.extend(entropy[0].cpu().tolist())
            nlls.extend(nll[0].cpu().tolist())
            top1s.extend(top1[0].cpu().tolist())
            token_ids.extend(cot_ids[start:end])
            cache = out.past_key_values
            carry_logits = out.logits[:, -1, :].detach()
            del logits, entropy, nll, top1, out
            if end % 2048 < args.chunk_size or end == score_len:
                print(f"  scored {end}/{score_len} tokens in "
                      f"{time.perf_counter() - t_score:.1f}s", flush=True)

        if args.validate_chunks:
            check_n = min(args.validate_tokens, score_len)
            combined = torch.tensor([prompt_ids + cot_ids[:check_n]],
                                    dtype=torch.long, device=device)
            direct = model(input_ids=combined, use_cache=False, logits_to_keep=0)
            start = len(prompt_ids) - 1
            direct_logits = direct.logits[:, start:start + check_n, :]
            direct_targets = combined[:, len(prompt_ids):len(prompt_ids) + check_n]
            _, direct_nll, _ = token_metrics(direct_logits, direct_targets)
            direct_values = direct_nll[0].tolist()
            differences = [abs(a - b) for a, b in zip(first_streamed_nll[:check_n],
                                                       direct_values)]
            error = max(differences)
            mean_error = sum(differences) / len(differences)
            print(f"chunk-vs-one-shot NLL differences (first {check_n}): "
                  f"max={error:.5f} mean={mean_error:.5f} "
                  f"above_0.1={sum(d > 0.1 for d in differences)}",
                  flush=True)
            validation = {
                "tokens": check_n, "max_abs_nll_difference": error,
                "mean_abs_nll_difference": mean_error,
                "token_count_above_0_1_nats": sum(d > 0.1 for d in differences),
            }
            if (mean_error > args.validation_mean_tolerance or
                    error > args.validation_max_tolerance):
                worst = sorted(range(check_n), key=lambda i: differences[i], reverse=True)[:8]
                print("largest validation differences: " + json.dumps([
                    {"token_index": i, "streamed_nll": first_streamed_nll[i],
                     "one_shot_nll": direct_values[i], "abs_diff": differences[i]}
                    for i in worst]), flush=True)
                raise RuntimeError("chunked forward differs systematically from one-shot")

    phase = ["thinking" if i < think_len else
             "boundary" if close_positions and i == think_len else "final"
             for i in positions]
    relative = [i / max(think_len - 1, 1) if i < think_len else None
                for i in positions]
    table = pa.table({
        "id": pa.array([row["id"]] * score_len),
        "run_id": pa.array([row["run_id"]] * score_len),
        "dataset": pa.array([row["_dataset"]] * score_len),
        "token_index": pa.array(positions, type=pa.int32()),
        "relative_think_position": pa.array(relative, type=pa.float32()),
        "phase": pa.array(phase),
        "token_id": pa.array(token_ids, type=pa.int32()),
        "entropy_nats": pa.array(entropies, type=pa.float32()),
        "surprisal_nats": pa.array(nlls, type=pa.float32()),
        "token_perplexity": pa.array([math.exp(value) for value in nlls], type=pa.float64()),
        "top1_probability": pa.array(top1s, type=pa.float32()),
    })
    metadata = {
        "id": row["id"], "model_path": args.model,
        "model_revision": Path(args.model).name,
        "prompt_tokens": len(prompt_ids), "cot_tokens_retokenized": len(cot_ids),
        "think_tokens_retokenized": think_len, "scored_tokens": score_len,
        "include_final": args.include_final,
        "has_close_think": bool(close_positions),
        "termination_reason": row["termination_reason"],
        "entropy_definition": "full-vocabulary raw softmax at temperature 1.0, before top-p",
        "surprisal_definition": "negative log probability of re-tokenized observed token",
        "token_perplexity_definition": "exp(token surprisal); segment perplexity is exp(mean surprisal), not mean token perplexity",
        "tokenization_caveat": "generation IDs were not saved; decoded CoT re-tokenized",
        "precision": "bf16 model logits; entropy/NLL calculated in fp32",
        "chunk_validation": validation,
        "wall_time_s": time.perf_counter() - started,
    }
    table = table.replace_schema_metadata({b"cot_metrics": json.dumps(metadata).encode()})
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=4096)
    os.replace(tmp, out_path)
    print(f"wrote {out_path}; mean H={sum(entropies)/score_len:.4f} "
          f"mean NLL={sum(nlls)/score_len:.4f}; elapsed={metadata['wall_time_s']:.1f}s",
          flush=True)


def main() -> None:
    args = parse_args()
    if args.id is not None:
        wanted_ids = [args.id]
    else:
        wanted_ids = [line.strip() for line in Path(args.ids_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#")]
    if len(wanted_ids) != len(set(wanted_ids)) or not wanted_ids:
        raise ValueError("ID list must be nonempty and unique")
    rows = load_rows(args.parquet, wanted_ids, args.dataset)
    todo = [row for row in rows if not output_path(args, row).exists()]
    if not todo:
        print("all selected rollouts already scored", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not available; run this on a scheduled GPU node")
    started = time.perf_counter()
    config = AutoConfig.from_pretrained(args.model, local_files_only=args.local_files_only)
    model_class = (Qwen3_5MoeForConditionalGeneration
                   if config.model_type == "qwen3_5_moe"
                   else Qwen3_5ForConditionalGeneration)
    model = model_class.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda",
        local_files_only=args.local_files_only, low_cpu_mem_usage=True,
    ).eval()
    torch.cuda.synchronize()
    print(f"model loaded in {time.perf_counter() - started:.1f}s; "
          f"selected={len(rows)} pending={len(todo)}", flush=True)
    for index, row in enumerate(todo, 1):
        trace_start = time.perf_counter()
        score_one(args, row, tok, model, trace_start)
        print(f"completed {index}/{len(todo)} selected traces", flush=True)


if __name__ == "__main__":
    main()
