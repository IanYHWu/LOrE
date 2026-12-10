#!/usr/bin/env python3
"""Annotate scaffold execution-CoT streams with the ordinary two-pass direction annotation.

The pilot selects a balanced subset of problems shared with the existing
32-trace Qwen3.5-9B ordinary-CoT experiment. For each problem it takes the
lowest scaffold sample index containing at least one execution call, selected
without inspecting score, length, or reasoning content. It concatenates only
execution private CoTs before ``</think>`` in layer/direction order. MR, final
answer, summaries, and explicit assigned-direction strings are excluded.

Each execution is preceded by a ``<<< EXECUTION layer=L sibling=S >>>`` line.
The two-pass prompts (``octile_prompts``) treat ``<<< ... >>>`` lines as the
start of a new model call, not as reasoning or a direction by themselves. The
combined stream is divided into ``--num-segments`` equal tokenizer-token
segments (default 8) and annotated with exactly the same two-pass prompts and
three roles as an ordinary CoT.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils import sha256_file
from .utils import safe_name
from .octile_extract import (
    PROMPT_VERSION as BASE_PROMPT_VERSION,
    SelectedTrace,
    annotate_trace,
    make_octiles,
)


PROMPT_VERSION = BASE_PROMPT_VERSION + "-scaffold-execution-v2"
GROUP_ORDER = (
    ("FOCS", "proof_writing"),
    ("FOCS", "proof_strategy"),
    ("STOC", "proof_writing"),
    ("STOC", "proof_strategy"),
)


@dataclass(frozen=True)
class ExecutionSpan:
    step_idx: int
    layer_idx: int
    direction_idx: int
    char_start: int
    char_end: int
    think_closed: bool


@dataclass(frozen=True)
class ScaffoldTrace:
    selected: SelectedTrace
    base_sample_idx: int | None
    spans: tuple[ExecutionSpan, ...]


def _read_parquet(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns).to_pylist()


def _manifest_path(path: Path) -> str:
    """Prefer a repository-relative path in committed provenance metadata."""
    repo_root = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(repo_root))
    except ValueError:
        return str(resolved)


def load_selected(args: argparse.Namespace) -> list[ScaffoldTrace]:
    """Select the paired pilot or a larger conference-balanced scaffold cohort."""
    base_manifest = json.loads(args.base_selection_manifest.read_text())
    source_rows = base_manifest["sources"]
    problem_meta = {row["problem_id"]: row for row in source_rows}

    final_rows = _read_parquet(
        args.data_dir / "final_answers.parquet",
        ["problem_id", "sample_idx", "problem"],
    )
    problems = {}
    for row in final_rows:
        problems.setdefault(row["problem_id"], row["problem"])

    step_rows = _read_parquet(
        args.data_dir / "steps.parquet",
        [
            "id",
            "problem_id",
            "sample_idx",
            "step_idx",
            "layer_idx",
            "role",
            "direction_idx",
            "raw",
        ],
    )
    executions: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in step_rows:
        if row["role"] != "e":
            continue
        key = row["problem_id"], int(row["sample_idx"])
        executions.setdefault(key, []).append(row)

    available_samples: dict[str, list[int]] = {}
    for problem_id, sample_idx in executions:
        available_samples.setdefault(problem_id, []).append(sample_idx)
    available_samples = {
        problem_id: sorted(set(samples))
        for problem_id, samples in available_samples.items()
    }

    chosen: list[dict[str, Any]] = []
    if args.selection_mode == "shared_base":
        by_group: dict[tuple[str, str], list[dict[str, Any]]] = {
            group: [] for group in GROUP_ORDER
        }
        for row in source_rows:
            group = row["conference"], row["prompt_type"]
            if group not in by_group or row["problem_id"] not in available_samples:
                continue
            by_group[group].append(
                {
                    **row,
                    "scaffold_sample_idx": available_samples[row["problem_id"]][0],
                }
            )

        per_group = args.num_traces // len(GROUP_ORDER)
        if args.num_traces % len(GROUP_ORDER):
            raise ValueError("num_traces must be divisible by four benchmark strata")
        for group in GROUP_ORDER:
            candidates = sorted(by_group[group], key=lambda row: row["problem_id"])
            if len(candidates) < per_group:
                raise ValueError(
                    f"only {len(candidates)} available candidates for {group}"
                )
            chosen.extend(candidates[:per_group])
    else:
        if args.num_traces % 2:
            raise ValueError("conference-balanced num_traces must be even")
        seed_manifest = json.loads(args.seed_selection_manifest.read_text())
        seed_rows = seed_manifest["sources"]
        target_per_conference = args.num_traces // 2
        for conference in ("FOCS", "STOC"):
            seeds = [
                row
                for row in seed_rows
                if row["conference"] == conference
                and row["problem_id"] in available_samples
            ]
            if len(seeds) > target_per_conference:
                raise ValueError(
                    f"seed has {len(seeds)} {conference} problems but target is "
                    f"{target_per_conference}"
                )
            seed_ids = {row["problem_id"] for row in seeds}
            candidates = sorted(
                problem_id
                for problem_id in available_samples
                if problem_id.startswith(f"{conference}_")
                and problem_id in problems
                and problem_id not in seed_ids
            )
            fill = candidates[: target_per_conference - len(seeds)]
            if len(seeds) + len(fill) < target_per_conference:
                raise ValueError(
                    f"only {len(seeds) + len(candidates)} scaffold problems for "
                    f"{conference}"
                )
            for row in seeds:
                sample_idx = int(row["scaffold_sample_idx"])
                if sample_idx not in available_samples[row["problem_id"]]:
                    raise ValueError(
                        f"seed sample unavailable: {row['problem_id']} sample {sample_idx}"
                    )
                chosen.append(
                    {
                        "problem_id": row["problem_id"],
                        "conference": conference,
                        "prompt_type": row.get("prompt_type", "unspecified"),
                        "source_sample_idx": row.get("base_sample_idx"),
                        "scaffold_sample_idx": sample_idx,
                    }
                )
            for problem_id in fill:
                meta = problem_meta.get(problem_id, {})
                chosen.append(
                    {
                        "problem_id": problem_id,
                        "conference": conference,
                        "prompt_type": meta.get("prompt_type", "unspecified"),
                        "source_sample_idx": meta.get("source_sample_idx"),
                        "scaffold_sample_idx": available_samples[problem_id][0],
                    }
                )

    traces = []
    for item in chosen:
        key = item["problem_id"], int(item["scaffold_sample_idx"])
        rows = sorted(
            executions[key],
            key=lambda row: (
                int(row["layer_idx"]),
                int(row["direction_idx"]),
                int(row["step_idx"]),
            ),
        )
        pieces: list[str] = []
        spans: list[ExecutionSpan] = []
        cursor = 0
        for row in rows:
            marker = (
                f"\n\n<<< EXECUTION layer={int(row['layer_idx'])} "
                f"sibling={int(row['direction_idx'])} >>>\n\n"
            )
            pieces.append(marker)
            cursor += len(marker)
            raw = row["raw"] or ""
            reasoning, close, _ = raw.partition("</think>")
            start = cursor
            pieces.append(reasoning)
            cursor += len(reasoning)
            spans.append(
                ExecutionSpan(
                    step_idx=int(row["step_idx"]),
                    layer_idx=int(row["layer_idx"]),
                    direction_idx=int(row["direction_idx"]),
                    char_start=start,
                    char_end=cursor,
                    think_closed=bool(close),
                )
            )
        trajectory_id = rows[0]["id"]
        traces.append(
            ScaffoldTrace(
                selected=SelectedTrace(
                    trajectory_id=trajectory_id,
                    problem_id=key[0],
                    sample_idx=key[1],
                    problem=problems[key[0]],
                    prompt_type=item.get("prompt_type", "unspecified"),
                    full_cot="".join(pieces),
                ),
                base_sample_idx=(
                    int(item["source_sample_idx"])
                    if item.get("source_sample_idx") is not None
                    else None
                ),
                spans=tuple(spans),
            )
        )
    return traces


def write_manifest(
    args: argparse.Namespace, traces: list[ScaffoldTrace]
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = (
        "two lexicographically first shared problems with a real scaffold "
        "execution trace per FOCS/STOC x proof-writing/strategy stratum; "
        "lowest available scaffold sample index"
        if args.selection_mode == "shared_base"
        else "retain every trace in the seed pilot, then add lexicographically "
        "first unused scaffold problems to equal FOCS/STOC counts; lowest "
        "available scaffold sample index for additions"
    )
    payload: dict[str, Any] = {
        "schema_version": 1,
        "selection": selection,
        "data_dir": _manifest_path(args.data_dir),
        "steps_sha256": sha256_file(args.data_dir / "steps.parquet"),
        "base_selection_manifest": _manifest_path(args.base_selection_manifest),
        "base_selection_manifest_sha256": sha256_file(args.base_selection_manifest),
        "num_traces": len(traces),
        "sources": [
            {
                "trajectory_id": trace.selected.trajectory_id,
                "problem_id": trace.selected.problem_id,
                "scaffold_sample_idx": trace.selected.sample_idx,
                "base_sample_idx": trace.base_sample_idx,
                "prompt_type": trace.selected.prompt_type,
                "conference": trace.selected.problem_id.split("_", 1)[0],
                "execution_count": len(trace.spans),
                "layers": sorted({span.layer_idx for span in trace.spans}),
                "all_executions_think_closed": all(
                    span.think_closed for span in trace.spans
                ),
            }
            for trace in traces
        ],
    }
    if args.selection_mode == "conference_balanced":
        payload.update(
            {
                "selection_mode": args.selection_mode,
                "seed_selection_manifest": _manifest_path(
                    args.seed_selection_manifest
                ),
                "seed_selection_manifest_sha256": sha256_file(
                    args.seed_selection_manifest
                ),
                "prompt_type_note": (
                    "prompt type is preserved where a problem occurs in the base-32 "
                    "or seed manifest; it is unavailable for other scaffold rows and "
                    "is not used for expanded-cohort selection"
                ),
            }
        )
    path = args.output_dir / "selection_manifest.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("selection manifest does not match current inputs")
    path.write_text(json.dumps(payload, indent=2) + "\n")


def write_spans(output_dir: Path, trace: ScaffoldTrace) -> None:
    path = output_dir / "spans" / f"{safe_name(trace.selected.trajectory_id)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "trajectory_id": trace.selected.trajectory_id,
        "problem_id": trace.selected.problem_id,
        "sample_idx": trace.selected.sample_idx,
        "spans": [span.__dict__ for span in trace.spans],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


async def process_trace(
    client: Any,
    tokenizer: Any,
    tokenizer_sha256: str,
    scaffold_trace: ScaffoldTrace,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> Path:
    return await annotate_trace(
        client,
        tokenizer,
        tokenizer_sha256,
        trace=scaffold_trace.selected,
        text=scaffold_trace.selected.full_cot,
        think_closed=all(span.think_closed for span in scaffold_trace.spans),
        prompt_version=PROMPT_VERSION,
        args=args,
        semaphore=semaphore,
    )


async def amain(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download
    from openai import AsyncOpenAI
    from tokenizers import Tokenizer

    traces = load_selected(args)
    write_manifest(args, traces)
    for trace in traces:
        write_spans(args.output_dir, trace)
    if args.only_problem_id:
        traces = [
            trace
            for trace in traces
            if trace.selected.problem_id == args.only_problem_id
        ]
        if not traces:
            raise ValueError(
                f"problem {args.only_problem_id!r} is not in the selected cohort"
            )
    local_tok = Path(args.tokenizer_repo)
    if local_tok.is_dir():
        tokenizer_path = local_tok / "tokenizer.json"
    elif local_tok.is_file():
        tokenizer_path = local_tok
    else:
        tokenizer_path = Path(hf_hub_download(args.tokenizer_repo, "tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_sha256 = sha256_file(tokenizer_path)
    print(
        f"traces={len(traces)} segments={args.num_segments} "
        f"calls={2 * len(traces) * args.num_segments} "
        f"tokenizer_sha256={tokenizer_sha256}",
        flush=True,
    )
    for trace in traces:
        chunks, count = make_octiles(
            tokenizer, trace.selected.full_cot, args.overlap_tokens, args.num_segments
        )
        print(
            trace.selected.problem_id,
            f"sample={trace.selected.sample_idx}",
            f"executions={len(trace.spans)}",
            f"tokens={count}",
            f"max_segment_tokens={max(c.end_token-c.start_token for c in chunks)}",
            flush=True,
        )
    if args.dry_run:
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    client = AsyncOpenAI(max_retries=0)
    semaphore = asyncio.Semaphore(args.concurrency)
    failures = []
    try:
        tasks = [
            process_trace(
                client, tokenizer, tokenizer_sha256, trace, args, semaphore
            )
            for trace in traces
        ]
        for completed, future in enumerate(asyncio.as_completed(tasks), 1):
            try:
                path = await future
                print(f"[{completed}/{len(tasks)}] {path}", flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"FAILED: {exc}", flush=True)
    finally:
        await client.close()
    if failures:
        raise RuntimeError(f"{len(failures)} trace(s) failed; rerun to resume")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing final_answers.parquet and e_steps.parquet.",
    )
    parser.add_argument(
        "--base-selection-manifest",
        type=Path,
        required=True,
        help="Path to the CoT octile selection_manifest.json.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=("shared_base", "conference_balanced"),
        default="shared_base",
    )
    parser.add_argument(
        "--seed-selection-manifest",
        type=Path,
        default=None,
        help="Seed selection_manifest.json (required when --selection-mode=conference_balanced).",
    )
    parser.add_argument("--num-traces", type=int, default=8)
    parser.add_argument(
        "--only-problem-id",
        help="process just this problem after constructing the full cohort manifest",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--tokenizer-repo", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--overlap-tokens", type=int, default=768)
    parser.add_argument("--num-segments", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.selection_mode == "conference_balanced" and args.seed_selection_manifest is None:
        parser.error("--seed-selection-manifest is required for --selection-mode conference_balanced")
    return args


if __name__ == "__main__":
    asyncio.run(amain(parse_args()))
