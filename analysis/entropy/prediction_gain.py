"""Score early-prefix and recent-window predictive gain on 4096-token blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from analysis.entropy.block_data import (
    find_subsequence,
    load_prefix_sources,
    load_selected_local,
)
from analysis.entropy.block_scoring import ScoreTask, run_tasks


DEFAULT_GAP_TEMPLATE = (
    "\n[HIDDEN REASONING: {hidden_tokens} tokens in {hidden_blocks} complete "
    "{block_size}-token block(s) omitted.]\n"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-jsonl",
                        help="Exact selected_sources.jsonl from prefix generation")
    source.add_argument("--rollout-jsonl", nargs="+",
                        help="Raw rollout shards for the legacy entropy panel")
    parser.add_argument("--problem-jsonl", nargs="+")
    parser.add_argument("--manifest")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--block-size", type=int, default=4096)
    parser.add_argument("--gap-template", default=DEFAULT_GAP_TEMPLATE)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batch-sequence-tokens", type=int, default=196608)
    parser.add_argument("--max-padding-tokens", type=int, default=4608)
    parser.add_argument("--score-chunk-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--limit-traces", type=int)
    parser.add_argument("--max-target-block", type=int)
    parser.add_argument("--save-token-metrics", action="store_true")
    parser.add_argument("--validate-batch", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--local-files-only", action="store_true", default=False,
                        help="Only load model/tokenizer from local cache or path.")
    parser.add_argument("--attn-implementation", default=None,
                        help="Transformers attention implementation (default: flash_attention_2 if installed else sdpa).")
    args = parser.parse_args()
    if args.block_size < 1 or args.world_size < 1 or not 0 <= args.rank < args.world_size:
        parser.error("invalid block size or rank/world-size")
    if args.rollout_jsonl and (not args.problem_jsonl or not args.manifest):
        parser.error("--rollout-jsonl requires --problem-jsonl and --manifest")
    if args.source_jsonl and (args.problem_jsonl or args.manifest):
        parser.error("--problem-jsonl/--manifest apply only to --rollout-jsonl")
    return args


def marker_ids(tokenizer, template: str, hidden_blocks: int,
               block_size: int) -> list[int]:
    text = template.format(
        hidden_tokens=hidden_blocks * block_size,
        hidden_blocks=hidden_blocks, block_size=block_size)
    return tokenizer.encode(text, add_special_tokens=False)


def task_path(out_dir: Path, rollout_id: str, target: int,
              condition: str, k: int | None) -> Path:
    digest = hashlib.sha256(rollout_id.encode()).hexdigest()[:20]
    label = condition if k is None else f"{condition}-k{k:03d}"
    return out_dir / "tasks" / digest / f"t{target:03d}-{label}.parquet"


def build_tasks(traces, tokenizer, out_dir: Path, block_size: int,
                gap_template: str,
                max_target_block: int | None = None) -> tuple[list[ScoreTask], list[dict]]:
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    tasks, coverage = [], []
    for trace in traces:
        prompt_ids = tokenizer.encode(trace.rendered_prompt, add_special_tokens=False)
        cot_ids = tokenizer.encode(trace.full_cot, add_special_tokens=False)
        close_start = find_subsequence(cot_ids, close_ids)
        if close_start is None:
            raise ValueError(f"no tokenized </think> in {trace.rollout_id}")
        reasoning = cot_ids[:close_start]
        block_count = len(reasoning) // block_size
        last_target = block_count - 1
        if max_target_block is not None:
            last_target = min(last_target, max_target_block)
        coverage.append({
            "id": trace.rollout_id, "problem_id": trace.problem_id,
            "sample_idx": trace.sample_idx, "prompt_tokens": len(prompt_ids),
            "reasoning_tokens": len(reasoning), "complete_blocks": block_count,
            "discarded_tail_tokens": len(reasoning) % block_size,
            "last_target_block": last_target,
        })
        digest_base = {
            "id": trace.rollout_id, "problem_id": trace.problem_id,
            "sample_idx": trace.sample_idx,
            "conference": trace.conference, "prompt_type": trace.prompt_type,
            "difficulty": trace.difficulty,
        }
        # t >= 2 ensures every restricted arm omits at least one block while
        # retaining at least one early/recent block.
        for target_index in range(2, last_target + 1):
            target_ids = tuple(reasoning[
                target_index * block_size:(target_index + 1) * block_size])
            full_context = tuple(prompt_ids + reasoning[:target_index * block_size])
            tasks.append(ScoreTask(
                key=(trace.rollout_id, target_index, "full", -1),
                prompt_ids=full_context, target_ids=target_ids,
                metadata={**digest_base, "target_block": target_index,
                          "condition": "full", "k": None,
                          "visible_blocks": target_index,
                          "hidden_blocks": 0},
                out_path=task_path(out_dir, trace.rollout_id, target_index, "full", None),
            ))
            for k in range(1, target_index):
                hidden = target_index - k
                gap = marker_ids(tokenizer, gap_template, hidden, block_size)
                early = tuple(prompt_ids + reasoning[:k * block_size] + gap)
                recent = tuple(
                    prompt_ids + gap
                    + reasoning[(target_index - k) * block_size:target_index * block_size])
                common = {**digest_base, "target_block": target_index, "k": k,
                          "visible_blocks": k, "hidden_blocks": hidden}
                tasks.append(ScoreTask(
                    key=(trace.rollout_id, target_index, "early_prefix", k),
                    prompt_ids=early, target_ids=target_ids,
                    metadata={**common, "condition": "early_prefix"},
                    out_path=task_path(out_dir, trace.rollout_id, target_index,
                                       "early_prefix", k),
                ))
                tasks.append(ScoreTask(
                    key=(trace.rollout_id, target_index, "recent_window", k),
                    prompt_ids=recent, target_ids=target_ids,
                    metadata={**common, "condition": "recent_window"},
                    out_path=task_path(out_dir, trace.rollout_id, target_index,
                                       "recent_window", k),
                ))
    return tasks, coverage


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer
    if args.source_jsonl:
        traces = load_prefix_sources(args.source_jsonl, args.limit_traces)
    else:
        traces = load_selected_local(
            args.rollout_jsonl, args.problem_jsonl, args.manifest, args.limit_traces)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    out_dir = Path(args.out_dir)
    tasks, coverage = build_tasks(
        traces, tokenizer, out_dir, args.block_size, args.gap_template,
        args.max_target_block)
    run_metadata = {
        "experiment": "prediction_gain", "model": args.model,
        "block_size": args.block_size, "gap_template": args.gap_template,
        "entropy": "exact full-vocabulary predictive entropy at temperature 1",
        "nll": "teacher-forced observed-token negative log-likelihood",
        "difference": "restricted context minus uninterrupted full prior context",
        "target_contract": (
            f"complete {args.block_size}-token blocks before </think>"),
        "source": args.source_jsonl or args.rollout_jsonl,
    }
    if args.rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "coverage.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({
            **run_metadata, "trace_count": len(traces),
            "total_task_count": len(tasks), "traces": coverage,
        }, indent=2) + "\n")
        os.replace(temporary, path)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer has no padding or EOS token")
    run_tasks(
        tasks, model_path=args.model, pad_token_id=pad_token_id,
        rank=args.rank, world_size=args.world_size, batch_size=args.batch_size,
        max_batch_sequence_tokens=args.max_batch_sequence_tokens,
        max_padding_tokens=args.max_padding_tokens,
        score_chunk_size=args.score_chunk_size,
        save_token_metrics=args.save_token_metrics,
        run_metadata=run_metadata, do_batch_validation=args.validate_batch,
        compute_entropy=True, local_files_only=args.local_files_only,
        attn_implementation=args.attn_implementation)


if __name__ == "__main__":
    main()
