#!/usr/bin/env python3
"""Annotate high-level directions in selected CoTs, segment by segment, in two passes.

See ``octile_prompts`` for the two passes. Each CoT's reasoning (the text before ``</think>``) is
split into ``--num-segments`` equal-token segments (default 8, i.e. octiles).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .utils import sha256_file
from .utils import read_checkpoint, safe_name
from .octile_prompts import (
    PASS1_SYSTEM_PROMPT,
    PASS2_SYSTEM_PROMPT,
    make_pass1_prompt,
    make_pass2_prompt,
)
from .octile_schema import (
    MoveEventNode,
    OctileAnnotation,
    OctileEventGraph,
    OctileGraphMetadata,
    OctileRecord,
    Pass1Annotation,
    Pass2Annotation,
    ProposedDirection,
)


PROMPT_VERSION = "segment-2pass-directions-v2"


@dataclass(frozen=True)
class SelectedTrace:
    trajectory_id: str
    problem_id: str
    sample_idx: int
    problem: str
    prompt_type: str
    full_cot: str


@dataclass(frozen=True)
class OctileChunk:
    octile: int
    start_token: int
    end_token: int
    start_char: int
    text: str
    overlap_text: str


def load_selected(
    cot_parquet: Path,
    prefix_parquet: Path,
    selection_manifest: Path | None,
    expected_traces: int,
) -> list[SelectedTrace]:
    import pyarrow.parquet as pq

    metadata_rows = pq.read_table(
        prefix_parquet,
        columns=[
            "source_rollout_id",
            "problem_id",
            "source_sample_idx",
            "problem",
            "prompt_type",
        ],
    ).to_pylist()
    metadata = {
        (row["problem_id"], int(row["source_sample_idx"])): row
        for row in metadata_rows
    }
    if selection_manifest is not None:
        manifest = json.loads(selection_manifest.read_text())
        wanted = {
            (item["problem_id"], int(item["source_sample_idx"])): item
            for item in manifest["sources"]
        }
    else:
        wanted = {
            key: {
                "source_rollout_id": row["source_rollout_id"],
                "problem_id": row["problem_id"],
                "source_sample_idx": int(row["source_sample_idx"]),
            }
            for key, row in metadata.items()
        }
    if len(wanted) != expected_traces:
        raise ValueError(
            f"selected {len(wanted)} source traces, expected {expected_traces}"
        )
    source_rows = pq.read_table(
        cot_parquet, columns=["id", "problem_id", "sample_idx", "full_cot"]
    ).to_pylist()
    matched = {
        (row["problem_id"], int(row["sample_idx"])): row
        for row in source_rows
        if (row["problem_id"], int(row["sample_idx"])) in wanted
    }
    missing = sorted(set(wanted) - set(matched))
    if missing:
        raise ValueError(f"selected source traces absent from candidate Parquet: {missing}")
    traces = []
    for key, item in sorted(wanted.items()):
        row, meta = matched[key], metadata[key]
        traces.append(
            SelectedTrace(
                trajectory_id=item["source_rollout_id"],
                problem_id=key[0],
                sample_idx=key[1],
                problem=meta["problem"],
                prompt_type=meta["prompt_type"],
                full_cot=row["full_cot"] or "",
            )
        )
    return traces


def write_selection_manifest(
    output_dir: Path,
    traces: list[SelectedTrace],
    cot_parquet: Path,
    prefix_parquet: Path,
) -> None:
    path = output_dir / "selection_manifest.json"
    payload = {
        "schema_version": 1,
        "selection": "all source rollouts in the prefix-continuation dataset",
        "cot_parquet": str(cot_parquet),
        "cot_parquet_sha256": sha256_file(cot_parquet),
        "prefix_parquet": str(prefix_parquet),
        "prefix_parquet_sha256": sha256_file(prefix_parquet),
        "num_traces": len(traces),
        "sources": [
            {
                "source_rollout_id": trace.trajectory_id,
                "problem_id": trace.problem_id,
                "source_sample_idx": trace.sample_idx,
                "prompt_type": trace.prompt_type,
                "conference": trace.problem_id.split("_", 1)[0],
            }
            for trace in traces
        ],
    }
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != payload:
            raise ValueError("selection manifest does not match current inputs")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def make_octiles(
    tokenizer: Any, reasoning: str, overlap_tokens: int, num_segments: int = 8
) -> tuple[list[OctileChunk], int]:
    """Split ``reasoning`` into ``num_segments`` consecutive equal-token chunks.

    Each chunk also carries up to ``overlap_tokens`` of the preceding text, which pass 1 sees as
    context only.
    """
    encoding = tokenizer.encode(reasoning, add_special_tokens=False)
    count = len(encoding.ids)
    if count < num_segments:
        raise ValueError(f"reasoning has only {count} tokens")
    boundaries = [round(count * index / num_segments) for index in range(num_segments + 1)]
    chunks = []
    for index in range(num_segments):
        start, end = boundaries[index], boundaries[index + 1]
        start_char = encoding.offsets[start][0] if start < count else len(reasoning)
        end_char = encoding.offsets[end - 1][1]
        overlap_start = max(0, start - overlap_tokens)
        overlap_char = encoding.offsets[overlap_start][0] if start else 0
        chunks.append(
            OctileChunk(
                octile=index + 1,
                start_token=start,
                end_token=end,
                start_char=start_char,
                text=reasoning[start_char:end_char],
                overlap_text=reasoning[overlap_char:start_char] if start else "",
            )
        )
    return chunks, count


def add_annotation(
    nodes: list[MoveEventNode], annotation: OctileAnnotation, chunk: OctileChunk
) -> None:
    for direction in annotation.directions:
        nodes.append(
            MoveEventNode(
                id=f"d{len(nodes) + 1:03d}",
                role=direction.role,
                title=direction.title,
                summary=direction.summary,
                octile=chunk.octile,
            )
        )


async def _parse(
    client: Any,
    args: argparse.Namespace,
    system: str,
    user: str,
    response_format: type,
    check: Callable[[Any], None] | None = None,
) -> Any:
    """One structured call with retries; each retry is told why the previous answer failed."""
    correction = ""
    last_error: Exception | None = None
    for attempt in range(args.max_attempts):
        try:
            response = await client.chat.completions.parse(
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user + correction},
                ],
                response_format=response_format,
            )
            message = response.choices[0].message
            if message.refusal:
                raise RuntimeError(message.refusal)
            if message.parsed is None:
                raise RuntimeError("structured response contained no parsed object")
            if check is not None:
                check(message.parsed)
            return message.parsed
        except Exception as exc:
            last_error = exc
            correction = (
                "\n\n# CORRECTION REQUIRED\n"
                f"Attempt {attempt + 1} was invalid: {type(exc).__name__}: {exc}\n"
                "Return a corrected complete answer."
            )
            if attempt + 1 < args.max_attempts:
                await asyncio.sleep(min(30, 2**attempt))
    assert last_error is not None
    raise last_error


async def annotate(
    client: Any,
    problem: str,
    chunk: OctileChunk,
    nodes: list[MoveEventNode],
    args: argparse.Namespace,
) -> OctileAnnotation:
    """Annotate one segment: pass 1 lists its directions, pass 2 gives each one role."""
    pass1 = await _parse(
        client,
        args,
        PASS1_SYSTEM_PROMPT,
        make_pass1_prompt(
            problem=problem,
            prior_nodes=nodes,
            segment=chunk.octile,
            overlap_text=chunk.overlap_text,
            chunk_text=chunk.text,
        ),
        Pass1Annotation,
    )
    count = len(pass1.directions)

    def one_role_each(parsed: Pass2Annotation) -> None:
        if len(parsed.roles) != count:
            raise ValueError(
                f"expected exactly {count} roles, one per numbered direction, got {len(parsed.roles)}"
            )

    pass2 = await _parse(
        client,
        args,
        PASS2_SYSTEM_PROMPT,
        make_pass2_prompt(
            problem=problem,
            prior_nodes=nodes,
            segment=chunk.octile,
            chunk_text=chunk.text,
            directions=pass1.directions,
        ),
        Pass2Annotation,
        one_role_each,
    )
    return OctileAnnotation(
        directions=[
            ProposedDirection(role=role, title=d.title, summary=d.summary)
            for d, role in zip(pass1.directions, pass2.roles)
        ]
    )


async def annotate_trace(
    client: Any,
    tokenizer: Any,
    tokenizer_sha256: str,
    *,
    trace: SelectedTrace,
    text: str,
    think_closed: bool,
    prompt_version: str,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> Path:
    """Annotate every segment of ``text`` in order and write the trace's graph JSON.

    Resumable: each finished segment is appended to a checkpoint, and a rerun replays the
    checkpoint (checking prompt version and chunk hash) before annotating the rest.
    """
    output = args.output_dir / "graphs" / f"{safe_name(trace.trajectory_id)}.json"
    if output.exists():
        OctileEventGraph.model_validate_json(output.read_text())
        return output
    chunks, reasoning_tokens = make_octiles(
        tokenizer, text, args.overlap_tokens, args.num_segments
    )
    checkpoint = args.output_dir / "checkpoints" / f"{safe_name(trace.trajectory_id)}.jsonl"
    rows = read_checkpoint(checkpoint)
    nodes: list[MoveEventNode] = []
    records: list[OctileRecord] = []

    def record(chunk: OctileChunk, annotation: OctileAnnotation) -> None:
        add_annotation(nodes, annotation, chunk)
        records.append(
            OctileRecord(
                octile=chunk.octile,
                start_token=chunk.start_token,
                end_token=chunk.end_token,
                annotation=annotation,
            )
        )

    for index, row in enumerate(rows):
        chunk = chunks[index]
        if (
            row["prompt_version"] != prompt_version
            or row["chunk_sha256"] != hashlib.sha256(chunk.text.encode()).hexdigest()
        ):
            raise ValueError(f"checkpoint mismatch for {trace.trajectory_id} segment {index + 1}")
        record(chunk, OctileAnnotation.model_validate(row["annotation"]))
    async with semaphore:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint.open("a") as handle:
            for chunk in chunks[len(rows):]:
                try:
                    annotation = await annotate(client, trace.problem, chunk, nodes, args)
                except Exception as exc:
                    raise RuntimeError(
                        f"{trace.trajectory_id} segment {chunk.octile}: {exc}"
                    ) from exc
                record(chunk, annotation)
                handle.write(json.dumps({
                    "prompt_version": prompt_version,
                    "octile": chunk.octile,
                    "chunk_sha256": hashlib.sha256(chunk.text.encode()).hexdigest(),
                    "annotation": annotation.model_dump(mode="json"),
                }, ensure_ascii=False) + "\n")
                handle.flush()
    graph = OctileEventGraph(
        metadata=OctileGraphMetadata(
            prompt_version=prompt_version,
            trajectory_id=trace.trajectory_id,
            problem_id=trace.problem_id,
            sample_idx=trace.sample_idx,
            judge_model=args.model,
            reasoning_effort=args.reasoning_effort,
            tokenizer_repo=args.tokenizer_repo,
            tokenizer_sha256=tokenizer_sha256,
            num_segments=args.num_segments,
            reasoning_tokens=reasoning_tokens,
            reasoning_chars=len(text),
            overlap_tokens=args.overlap_tokens,
            think_closed=think_closed,
        ),
        problem=trace.problem,
        nodes=nodes,
        octiles=records,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(graph.model_dump_json(indent=2) + "\n")
    return output


async def process_trace(
    client: Any,
    tokenizer: Any,
    tokenizer_sha256: str,
    trace: SelectedTrace,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
) -> Path:
    reasoning, marker, _ = trace.full_cot.partition("</think>")
    return await annotate_trace(
        client,
        tokenizer,
        tokenizer_sha256,
        trace=trace,
        text=reasoning,
        think_closed=bool(marker),
        prompt_version=PROMPT_VERSION,
        args=args,
        semaphore=semaphore,
    )


async def amain(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download
    from openai import AsyncOpenAI
    from tokenizers import Tokenizer

    traces = load_selected(
        args.cot_parquet,
        args.prefix_parquet,
        args.selection_manifest,
        args.num_traces,
    )
    write_selection_manifest(args.output_dir, traces, args.cot_parquet, args.prefix_parquet)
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
        f"calls={2 * len(traces) * args.num_segments} tokenizer_sha256={tokenizer_sha256}",
        flush=True,
    )
    if args.dry_run:
        for trace in traces:
            print(trace.trajectory_id, trace.prompt_type)
        return
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    client = AsyncOpenAI(max_retries=0)
    semaphore = asyncio.Semaphore(args.concurrency)
    failures = []
    try:
        tasks = [process_trace(client, tokenizer, tokenizer_sha256, trace, args, semaphore) for trace in traces]
        for completed, future in enumerate(asyncio.as_completed(tasks), 1):
            try:
                path = await future
                print(f"[{completed}/{len(tasks)}] {path}", flush=True)
            except Exception as exc:
                failures.append(str(exc)); print(f"FAILED: {exc}", flush=True)
    finally:
        await client.close()
    if failures:
        raise RuntimeError(f"{len(failures)} trace(s) failed; rerun to resume")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cot-parquet", type=Path, required=True)
    parser.add_argument("--prefix-parquet", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--num-traces", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--tokenizer-repo", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--overlap-tokens", type=int, default=768)
    parser.add_argument("--num-segments", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(amain(parse_args()))
