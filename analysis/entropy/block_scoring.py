"""Shared exact full-vocabulary scorer used by the MI experiments."""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch


@dataclass(frozen=True)
class ScoreTask:
    key: tuple
    prompt_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    metadata: dict
    out_path: Path

    @property
    def estimated_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.target_ids)


def assign_tasks(tasks: list[ScoreTask], world_size: int) -> list[list[ScoreTask]]:
    """Deterministic longest-processing-time assignment across GPU workers."""
    ordered = sorted(tasks, key=lambda task: (-task.estimated_tokens, task.key))
    bins: list[list[ScoreTask]] = [[] for _ in range(world_size)]
    loads = [0] * world_size
    for task in ordered:
        rank = min(range(world_size), key=lambda value: (loads[value], value))
        bins[rank].append(task)
        loads[rank] += task.estimated_tokens
    return bins


def make_batches(tasks: list[ScoreTask], batch_size: int,
                 max_batch_sequence_tokens: int,
                 max_padding_tokens: int) -> list[list[ScoreTask]]:
    """Pack equal-target, similar-context tasks under a padded-token budget."""
    ordered = sorted(tasks, key=lambda task: (
        len(task.target_ids), len(task.prompt_ids), task.key))
    batches: list[list[ScoreTask]] = []
    current: list[ScoreTask] = []
    for task in ordered:
        candidate = [*current, task]
        prompt_lengths = [len(item.prompt_ids) for item in candidate]
        target_lengths = {len(item.target_ids) for item in candidate}
        sequence_length = max(prompt_lengths) + max(target_lengths)
        valid = (
            len(candidate) <= batch_size
            and len(target_lengths) == 1
            and sequence_length * len(candidate) <= max_batch_sequence_tokens
            and max(prompt_lengths) - min(prompt_lengths) <= max_padding_tokens
        )
        if current and not valid:
            batches.append(current)
            current = [task]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def token_metrics(logits: torch.Tensor,
                  targets: torch.Tensor,
                  compute_entropy: bool = True) -> tuple[torch.Tensor | None, ...]:
    """Exact entropy (optional) and observed-token NLL over the vocabulary."""
    values = logits.float()
    log_z = torch.logsumexp(values, dim=-1)
    entropy = None
    if compute_entropy:
        probabilities = torch.softmax(values, dim=-1)
        entropy = (log_z - (probabilities * values).sum(dim=-1)).clamp_min_(0)
    target_logits = values.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll = log_z - target_logits
    top1 = (values.max(dim=-1).values - log_z).exp()
    return entropy, nll, top1


def score_batch(model, tasks: list[ScoreTask], pad_token_id: int,
                score_chunk_size: int,
                save_token_metrics: bool = False,
                compute_entropy: bool = True) -> list[dict]:
    """One full-sequence backbone pass, with a chunked vocabulary projection.

    Qwen3.5 contains recurrent hybrid layers whose state is not preserved by
    generic multi-token cache updates. Evaluating the complete padded sequence
    once is exact; chunking only the LM head bounds the logits allocation.
    """
    if not tasks:
        return []
    target_lengths = {len(task.target_ids) for task in tasks}
    if len(target_lengths) != 1:
        raise ValueError("all tasks in a batch must have the same target length")
    target_length = target_lengths.pop()
    device = next(model.parameters()).device
    batch_size = len(tasks)
    max_prompt = max(len(task.prompt_ids) for task in tasks)
    input_ids = torch.full(
        (batch_size, max_prompt + target_length), pad_token_id,
        dtype=torch.long, device=device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, task in enumerate(tasks):
        prompt_length = len(task.prompt_ids)
        input_ids[index, max_prompt - prompt_length:max_prompt] = torch.tensor(
            task.prompt_ids, dtype=torch.long, device=device)
        input_ids[index, max_prompt:] = torch.tensor(
            task.target_ids, dtype=torch.long, device=device)
        attention_mask[index, max_prompt - prompt_length:] = 1
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp_min(0)

    with torch.inference_mode():
        hidden = model.model(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, use_cache=False,
        )[0]
        targets = input_ids[:, max_prompt:]
        entropy_sum = torch.zeros(batch_size, dtype=torch.float64)
        nll_sum = torch.zeros(batch_size, dtype=torch.float64)
        top1_sum = torch.zeros(batch_size, dtype=torch.float64)
        entropy_values = [[] for _ in tasks]
        nll_values = [[] for _ in tasks]
        for start in range(0, target_length, score_chunk_size):
            end = min(target_length, start + score_chunk_size)
            logits = model.lm_head(
                hidden[:, max_prompt - 1 + start:max_prompt - 1 + end])
            entropy, nll, top1 = token_metrics(
                logits, targets[:, start:end], compute_entropy)
            nll_cpu, top1_cpu = (value.double().cpu() for value in (nll, top1))
            nll_sum += nll_cpu.sum(dim=1)
            top1_sum += top1_cpu.sum(dim=1)
            entropy_cpu = entropy.double().cpu() if entropy is not None else None
            if entropy_cpu is not None:
                entropy_sum += entropy_cpu.sum(dim=1)
            if save_token_metrics:
                for index in range(batch_size):
                    if entropy_cpu is not None:
                        entropy_values[index].extend(entropy_cpu[index].tolist())
                    nll_values[index].extend(nll_cpu[index].tolist())
            del logits, entropy, nll, top1

    results = []
    for index in range(batch_size):
        mean_nll = float(nll_sum[index] / target_length)
        result = {
            "nll_sum_nats": float(nll_sum[index]),
            "mean_nll_nats": mean_nll,
            "perplexity": math.exp(min(mean_nll, 100.0)),
            "mean_top1_probability": float(top1_sum[index] / target_length),
        }
        if compute_entropy:
            result["entropy_sum_nats"] = float(entropy_sum[index])
            result["mean_entropy_nats"] = float(entropy_sum[index] / target_length)
        if save_token_metrics:
            if compute_entropy:
                result["entropy_nats"] = entropy_values[index]
            result["nll_nats"] = nll_values[index]
        results.append(result)
    return results


def validate_batch(model, tasks: list[ScoreTask], pad_token_id: int,
                   score_chunk_size: int, validation_tokens: int = 128,
                   mean_tolerance: float = 0.03,
                   max_tolerance: float = 0.5,
                   compute_entropy: bool = True) -> dict | None:
    """Guard against padding-sensitive model behavior before a long run."""
    if len(tasks) < 2:
        return None
    shortened = [ScoreTask(
        key=task.key, prompt_ids=task.prompt_ids,
        target_ids=task.target_ids[:validation_tokens],
        metadata=task.metadata, out_path=task.out_path,
    ) for task in tasks]
    batched = score_batch(
        model, shortened, pad_token_id, score_chunk_size, True, compute_entropy)[0]
    single = score_batch(
        model, shortened[:1], pad_token_id, score_chunk_size, True, compute_entropy)[0]
    entropy_diff = ([abs(a - b) for a, b in zip(
        batched["entropy_nats"], single["entropy_nats"])] if compute_entropy else [])
    nll_diff = [abs(a - b) for a, b in zip(
        batched["nll_nats"], single["nll_nats"])]
    result = {
        "tokens": len(shortened[0].target_ids), "batch_size": len(tasks),
        "mean_abs_entropy_difference": (
            sum(entropy_diff) / len(entropy_diff) if entropy_diff else None),
        "max_abs_entropy_difference": max(entropy_diff) if entropy_diff else None,
        "mean_abs_nll_difference": sum(nll_diff) / len(nll_diff),
        "max_abs_nll_difference": max(nll_diff),
    }
    means = [result["mean_abs_nll_difference"]]
    if compute_entropy:
        means.append(result["mean_abs_entropy_difference"])
    if max(means) > mean_tolerance or max(entropy_diff + nll_diff) > max_tolerance:
        raise RuntimeError(f"padded batch differs from singleton: {result}")
    return result


def write_result(task: ScoreTask, metrics: dict, run_metadata: dict,
                 wall_time_s: float) -> None:
    row = {
        **task.metadata,
        "prompt_tokens": len(task.prompt_ids),
        "target_tokens": len(task.target_ids),
        **metrics,
        "wall_time_s": wall_time_s,
    }
    table = pa.Table.from_pylist([row]).replace_schema_metadata({
        b"mutual_info": json.dumps(run_metadata, sort_keys=True).encode(),
    })
    task.out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = task.out_path.with_suffix(".parquet.tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, task.out_path)


def validate_existing_result(task: ScoreTask, run_metadata: dict) -> None:
    """Reject stale results rather than silently mixing run configurations."""
    try:
        schema = pq.read_schema(task.out_path)
        raw_metadata = (schema.metadata or {}).get(b"mutual_info")
        if raw_metadata is None:
            raise ValueError("missing mutual_info schema metadata")
        stored_metadata = json.loads(raw_metadata)
        mismatched_config = {
            key: (stored_metadata.get(key), value)
            for key, value in run_metadata.items()
            if stored_metadata.get(key) != value
        }
        if mismatched_config:
            raise ValueError(f"run configuration differs: {mismatched_config}")
        columns = list(task.metadata)
        stored_task = pq.read_table(task.out_path, columns=columns).to_pylist()
        if len(stored_task) != 1:
            raise ValueError(f"expected one result row, found {len(stored_task)}")
        mismatched_task = {
            key: (stored_task[0].get(key), value)
            for key, value in task.metadata.items()
            if stored_task[0].get(key) != value
        }
        if mismatched_task:
            raise ValueError(f"task identity differs: {mismatched_task}")
    except Exception as exc:
        raise ValueError(
            f"incompatible existing result {task.out_path}; use a fresh --out-dir"
        ) from exc


def load_model(path: str, *, local_files_only: bool = False,
               attn_implementation: str | None = None):
    from transformers import (AutoConfig, Qwen3_5ForConditionalGeneration,
                              Qwen3_5MoeForConditionalGeneration)
    config = AutoConfig.from_pretrained(path, local_files_only=local_files_only)
    model_class = (Qwen3_5MoeForConditionalGeneration
                   if config.model_type == "qwen3_5_moe"
                   else Qwen3_5ForConditionalGeneration)
    if attn_implementation is None:
        try:
            import flash_attn  # noqa: F401
            attn_implementation = "flash_attention_2"
        except ImportError:
            attn_implementation = "sdpa"
    return model_class.from_pretrained(
        path, dtype=torch.bfloat16, device_map="cuda",
        local_files_only=local_files_only, low_cpu_mem_usage=True,
        attn_implementation=attn_implementation,
    ).eval()


def run_tasks(tasks: list[ScoreTask], *, model_path: str, pad_token_id: int,
              rank: int, world_size: int, batch_size: int,
              max_batch_sequence_tokens: int, max_padding_tokens: int,
              score_chunk_size: int, save_token_metrics: bool,
              run_metadata: dict, do_batch_validation: bool = True,
              compute_entropy: bool = True,
              local_files_only: bool = False,
              attn_implementation: str | None = None) -> None:
    """Shard, batch, validate, score, and atomically persist generic tasks."""
    assigned = assign_tasks(tasks, world_size)[rank]
    pending = []
    for task in assigned:
        if task.out_path.exists():
            validate_existing_result(task, run_metadata)
        else:
            pending.append(task)
    batches = make_batches(
        pending, batch_size, max_batch_sequence_tokens, max_padding_tokens)
    print(f"rank={rank}/{world_size} all={len(tasks)} assigned={len(assigned)} "
          f"pending={len(pending)} batches={len(batches)}", flush=True)
    if not pending:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; run on a scheduled compute node")
    started = time.perf_counter()
    model = load_model(model_path, local_files_only=local_files_only,
                       attn_implementation=attn_implementation)
    torch.cuda.synchronize()
    print(f"rank={rank} model_loaded_s={time.perf_counter() - started:.1f}", flush=True)
    validation = None
    if do_batch_validation:
        candidate = next((batch for batch in batches if len(batch) >= 2), None)
        if candidate:
            validation = validate_batch(
                model, candidate, pad_token_id, score_chunk_size,
                compute_entropy=compute_entropy)
            print(f"rank={rank} batch_validation={json.dumps(validation)}", flush=True)
    metadata = {**run_metadata, "batch_validation": validation}
    for batch_index, batch in enumerate(batches, 1):
        batch_started = time.perf_counter()
        metrics = score_batch(
            model, batch, pad_token_id, score_chunk_size, save_token_metrics,
            compute_entropy)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - batch_started
        for task, result in zip(batch, metrics):
            write_result(task, result, metadata, elapsed / len(batch))
        lengths = [len(task.prompt_ids) for task in batch]
        print(f"rank={rank} batch={batch_index}/{len(batches)} size={len(batch)} "
              f"prompt={min(lengths)}..{max(lengths)} "
              f"target={len(batch[0].target_ids)} time_s={elapsed:.1f}", flush=True)
