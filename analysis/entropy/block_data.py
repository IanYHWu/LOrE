"""Load the local Qwen3.5 TCSBench exports without changing their prompts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Trace:
    rollout_id: str
    problem_id: str
    sample_idx: int
    rendered_prompt: str
    full_cot: str
    conference: str | None = None
    prompt_type: str | None = None
    difficulty: str | None = None


def iter_jsonl(paths: Iterable[str]):
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"invalid JSON at {path}:{line_number}") from exc


def load_selected_local(rollout_paths: list[str], problem_paths: list[str],
                        manifest_path: str,
                        limit: int | None = None) -> list[Trace]:
    manifest = json.loads(Path(manifest_path).read_text())
    selected = manifest.get("selected", [])[:limit]
    if not selected:
        raise ValueError("selection manifest has no selected rows")
    pairs = {(row["problem_id"], int(row["sample_idx"])): row for row in selected}
    selected_problem_ids = {problem_id for problem_id, _ in pairs}
    problems = {}
    for row in iter_jsonl(problem_paths):
        if row.get("problem_id") in selected_problem_ids:
            problems[row["problem_id"]] = row
    missing = selected_problem_ids - problems.keys()
    if missing:
        raise ValueError(f"missing exact rendered prompts: {sorted(missing)}")
    found = {}
    for row in iter_jsonl(rollout_paths):
        pair = row.get("problem_id"), int(row.get("sample_idx", -1))
        selected_row = pairs.get(pair)
        if selected_row is None:
            continue
        raw = ((row.get("finals") or {}).get("0") or {}).get("final_raw")
        if not raw:
            raise ValueError(f"empty selected rollout: {pair}")
        rendered_prompt = problems[pair[0]].get("prompt")
        if not rendered_prompt:
            raise ValueError(f"empty rendered prompt: {pair[0]}")
        rollout_id = selected_row["id"]
        found[rollout_id] = Trace(
            rollout_id=rollout_id, problem_id=pair[0], sample_idx=pair[1],
            rendered_prompt=rendered_prompt, full_cot=raw,
            conference=selected_row.get("conference") or problems[pair[0]].get("conf"),
            prompt_type=problems[pair[0]].get("prompt_type"),
            difficulty=problems[pair[0]].get("difficulty"))
    absent = [row["id"] for row in selected if row["id"] not in found]
    if absent:
        raise ValueError(f"selected rollouts absent from local shards: {absent}")
    return [found[row["id"]] for row in selected]


def load_prefix_sources(path: str, limit: int | None = None) -> list[Trace]:
    """Load the exact 32 source traces used for prefix-continuation sampling."""
    traces = []
    for row in iter_jsonl([path]):
        if not row.get("generation_prompt") or not row.get("source_full_cot"):
            raise ValueError(f"prefix source lacks prompt or CoT: {row.get('source_rollout_id')}")
        traces.append(Trace(
            rollout_id=row["source_rollout_id"],
            problem_id=row["problem_id"],
            sample_idx=int(row["source_sample_idx"]),
            rendered_prompt=row["generation_prompt"],
            full_cot=row["source_full_cot"],
            conference=row.get("conf"), prompt_type=row.get("prompt_type"),
            difficulty=row.get("difficulty"),
        ))
    if len({trace.rollout_id for trace in traces}) != len(traces):
        raise ValueError("duplicate rollout IDs in prefix sources")
    return traces[:limit]


def find_subsequence(values: list[int], pattern: list[int]) -> int | None:
    """Return the first exact token-subsequence match, if one exists."""
    if not pattern:
        return None
    for start in range(len(values) - len(pattern) + 1):
        if values[start:start + len(pattern)] == pattern:
            return start
    return None
