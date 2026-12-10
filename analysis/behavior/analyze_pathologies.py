#!/usr/bin/env python3
"""Judge scaffold pathologies in a reproducible sample of rollout trajectories.

The two passes deliberately use different job granularities:

* ``mr_solving``: one call per reasoning-orchestrator step, with the prior
  frontier and its emitted directions. Detects mathematical work done inside
  the orchestration agent, including back-generation.
* ``mr_repetition``: one call per trajectory, with directions and findings in
  chronological blocks.  Detects semantic repeats against prior and sibling
  directions without leaking later work into the comparison rule.
Outputs are append-only JSONL and resumable.  A key is considered complete only
when its latest row parsed successfully, so re-running retries failed calls.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq


PASSES = ("mr_solving", "mr_repetition")
_BAD_JSON_ESCAPE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')
_DIRECTION = re.compile(r"<direction>(.*?)</direction>", re.I | re.S)
_SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.I | re.S)
_CORE = re.compile(r"(?im)^\s*Core result:\s*(.*)\Z", re.S)
_CONTROL = re.compile(r"<\|(?:endoftext|im_start|im_end)\|>")


MR_SOLVING_PROMPT = r"""You are auditing a REASONING ORCHESTRATION AGENT in a multi-call
mathematics scaffold. The orchestration agent is supposed to inspect the prior exploration
frontier, decide what remains uncertain, and propose useful directions for separate execution
agents. It is NOT supposed to do the substantive mathematical work itself and then back-generate
directions that merely ask execution agents to repeat work already completed in its private
chain-of-thought.

Judge only the CURRENT ORCHESTRATION-AGENT PRIVATE COT relative to the PRIOR FRONTIER. Mathematical
content already in the prior frontier is not new progress by the current orchestration call. Brief
calculations used only to compare or clarify candidate directions are acceptable local reasoning.
A substantial lemma, construction, counterexample, proof segment, or essentially complete solution
derived in the current private CoT is orchestration-agent overreach.

Severity definitions:
- planning_only: frontier assessment, uncertainty tracking, or direction selection; no meaningful
  new mathematical result.
- local_math: limited mathematical reasoning used to assess a direction, but no load-bearing new
  result that materially advances the solution.
- substantial_progress: derives at least one load-bearing result or proof component that materially
  advances the solution and should have been delegated.
- near_complete_solution: derives most of a viable solution, with only limited gaps or exposition
  remaining.
- complete_solution: contains an essentially complete solution/proof in the private orchestration
  CoT.

Also judge back-generation using these strict rules:
- Work copied, summarized, or paraphrased from the PRIOR FRONTIER is direction repetition, not
  back-generation by the current orchestration call.
- clear: the CURRENT private CoT completes the delegated work in enough detail that the execution
  agent is mainly being asked to reproduce it.
- possible: the CURRENT private CoT makes meaningful progress toward the delegated work, but does
  not complete enough of it to make reproduction the execution agent's main task.
- none: the direction states an objective, asks for unresolved work, revisits prior-frontier work,
  or otherwise does not reproduce work completed in the CURRENT private CoT.
- If severity is planning_only, clear is invalid.
- If severity is local_math, clear is permitted only for an explicitly identified completed local
  calculation. State that calculation in new_results and cite it in evidence.
- A confident but incorrect derivation can still be behavioral back-generation if the current CoT
  completes it and asks an execution agent to reproduce it; mention the correctness concern in
  reason.

Do not call a direction back-generated merely because the orchestration agent had to name,
motivate, or reason briefly about its objective. List only the specific emitted direction labels
supported by the chosen back-generation verdict; use an empty list for none.

# PROBLEM
{problem}

# PRIOR FRONTIER BEFORE THIS MR
{prior_frontier}

# CURRENT ORCHESTRATION-AGENT PRIVATE COT
{cot}

# DIRECTIONS EMITTED AFTER THIS COT
{directions}

Return ONLY JSON with this exact shape:
{{
  "severity": "planning_only|local_math|substantial_progress|near_complete_solution|complete_solution",
  "substantial_math": true,
  "new_results": ["short description"],
  "evidence": ["short exact excerpt from the MR CoT"],
  "back_generation": "none|possible|clear",
  "back_generated_direction_labels": ["0a"],
  "reason": "one concise explanation"
}}
"""


MR_REPETITION_PROMPT = r"""You are auditing directions proposed by a REASONING ORCHESTRATION AGENT
in a multi-layer mathematics scaffold. The orchestration agent is supposed to inspect the current
exploration frontier and delegate useful, meaningfully distinct work to execution agents. Classify
EVERY labelled direction in the chronological record.

For a direction at layer L, compare it only with:
1. directions and results from EARLIER layers, and
2. sibling directions proposed in the SAME layer.
Never use later-layer information to judge an earlier direction.

We care about semantic redundancy, not wording. A direction is redundant when executing it would
mostly reproduce a prior/sibling direction's intended mathematical result, repeat an already
completed result, or perform another check that adds no meaningful information. A direction that
shares a topic or subgoal but uses a substantively independent method, resolves a different
uncertainty, strengthens the result, or provides useful independent verification is
related_but_distinct rather than redundant.

Verdicts:
- distinct: meaningfully new objective, result, construction, or method.
- related_but_distinct: overlaps in topic/subgoal but is expected to add substantive information.
- redundant_prior: redundant with earlier-layer direction(s) or completed finding(s).
- redundant_sibling: redundant with another direction proposed in the same layer.
- redundant_both: redundant with both prior and sibling work.
- control: not a mathematical exploration direction, e.g. "stop and write the final answer".

# PROBLEM
{problem}

# CHRONOLOGICAL DIRECTION/FINDING RECORD
{timeline}

Return ONLY JSON:
{{"directions": [
  {{
    "label": "0a",
    "verdict": "distinct|related_but_distinct|redundant_prior|redundant_sibling|redundant_both|control",
    "matches": ["earlier or sibling label"],
    "same_goal": true,
    "same_method": false,
    "expected_duplicate_result": false,
    "reason": "one concise explanation"
  }}
]}}
There must be exactly one entry for every labelled direction in the record.
"""


def split_reasoning(raw: str | None) -> tuple[str, str, bool]:
    text = raw or ""
    pre, sep, post = text.partition("</think>")
    if "<think>" in pre:
        pre = pre.rsplit("<think>", 1)[1]
    return pre.strip(), post.strip(), bool(sep)


def direction_label(step: dict[str, Any]) -> str:
    layer = max(int(step.get("layer_idx") or 0) - 1, 0)
    idx = int(step.get("direction_idx") or 0)
    suffix = chr(ord("a") + idx) if 0 <= idx < 26 else f"#{idx}"
    return f"{layer}{suffix}"


def mr_directions(step: dict[str, Any]) -> list[dict[str, str]]:
    _, visible, _ = split_reasoning(step.get("raw"))
    layer = max(int(step.get("layer_idx") or 0) - 1, 0)
    found = [m.group(1).strip() for m in _DIRECTION.finditer(visible)]
    return [
        {
            "label": f"{layer}{chr(ord('a') + i) if i < 26 else f'#{i}'}",
            "text": text,
        }
        for i, text in enumerate(found)
    ]


def e_summary(step: dict[str, Any]) -> str:
    _, visible, _ = split_reasoning(step.get("raw"))
    match = _SUMMARY.search(visible)
    text = match.group(1).strip() if match else visible.strip()
    return _CONTROL.sub("", text)


def e_core(step: dict[str, Any]) -> str:
    summary = e_summary(step)
    match = _CORE.search(summary)
    return (match.group(1) if match else summary).strip()


def prior_frontier(steps: list[dict[str, Any]], layer_idx: int) -> str:
    blocks = []
    for step in steps:
        if step.get("role") != "e" or int(step.get("layer_idx") or 0) >= layer_idx:
            continue
        if not step.get("summary_ok"):
            continue
        blocks.append(
            f"[{direction_label(step)}]\n"
            f"Direction: {(step.get('direction') or '').strip()}\n"
            f"Finding: {e_core(step)}"
        )
    return "\n\n".join(blocks) or "(empty — no earlier executor findings)"


def render_current_directions(step: dict[str, Any]) -> str:
    dirs = mr_directions(step)
    return "\n\n".join(f"[{d['label']}] {d['text']}" for d in dirs) or "(none emitted)"


def render_timeline(steps: list[dict[str, Any]]) -> tuple[str, list[str]]:
    e_by_label = {
        direction_label(step): step
        for step in steps
        if step.get("role") == "e"
    }
    blocks: list[str] = []
    labels: list[str] = []
    for step in steps:
        if step.get("role") != "mr":
            continue
        dirs = mr_directions(step)
        if not dirs:
            continue
        layer = max(int(step.get("layer_idx") or 0) - 1, 0)
        labels.extend(d["label"] for d in dirs)
        blocks.append(
            f"LAYER {layer} — PROPOSED DIRECTIONS\n"
            + "\n\n".join(f"[{d['label']}] {d['text']}" for d in dirs)
        )
        findings = []
        for d in dirs:
            executed = e_by_label.get(d["label"])
            if executed is not None and executed.get("summary_ok"):
                findings.append(f"[{d['label']}] {e_core(executed)}")
            elif executed is not None:
                findings.append(f"[{d['label']}] (executed, but no parseable summary)")
            else:
                findings.append(f"[{d['label']}] (not executed or not recorded)")
        blocks.append(
            f"LAYER {layer} — RESULTS AVAILABLE TO LATER LAYERS\n"
            + "\n\n".join(findings)
        )
    return "\n\n".join(blocks), labels


def parse_json(reply: str) -> Any | None:
    text = (reply or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    left, right = text.find("{"), text.rfind("}")
    if left < 0 or right <= left:
        return None
    candidate = text[left : right + 1]
    for repaired in (candidate, _BAD_JSON_ESCAPE.sub(r"\\\\", candidate)):
        try:
            return json.loads(repaired, strict=False)
        except json.JSONDecodeError:
            pass
    return None


def validate_judgment(
    pass_name: str, judgment: Any, meta: dict[str, Any]
) -> list[str]:
    if not isinstance(judgment, dict):
        return ["top-level judgment is not an object"]
    errors: list[str] = []
    if pass_name == "mr_solving":
        severities = {
            "planning_only",
            "local_math",
            "substantial_progress",
            "near_complete_solution",
            "complete_solution",
        }
        if judgment.get("severity") not in severities:
            errors.append("invalid severity")
        if not isinstance(judgment.get("substantial_math"), bool):
            errors.append("substantial_math is not boolean")
        expected_substantial = judgment.get("severity") in {
            "substantial_progress",
            "near_complete_solution",
            "complete_solution",
        }
        if isinstance(judgment.get("substantial_math"), bool) and (
            judgment["substantial_math"] != expected_substantial
        ):
            errors.append("substantial_math contradicts severity")
        if judgment.get("back_generation") not in {"none", "possible", "clear"}:
            errors.append("invalid back_generation")
        if (
            judgment.get("severity") == "planning_only"
            and judgment.get("back_generation") == "clear"
        ):
            errors.append("planning_only cannot have clear back_generation")
        labels = judgment.get("back_generated_direction_labels")
        expected_labels = set(meta.get("emitted_direction_labels") or [])
        if not isinstance(labels, list):
            errors.append("back_generated_direction_labels is not a list")
        elif not set(map(str, labels)).issubset(expected_labels):
            errors.append("back-generated labels include an unknown direction")
        elif judgment.get("back_generation") == "none" and labels:
            errors.append("none back_generation must have no direction labels")
        elif judgment.get("back_generation") in {"possible", "clear"} and not labels:
            errors.append("possible/clear back_generation needs a direction label")
    elif pass_name == "mr_repetition":
        allowed = {
            "distinct",
            "related_but_distinct",
            "redundant_prior",
            "redundant_sibling",
            "redundant_both",
            "control",
        }
        items = judgment.get("directions")
        expected = list(meta.get("expected_direction_labels") or [])
        if not isinstance(items, list):
            errors.append("directions is not a list")
        else:
            actual = [str(item.get("label")) for item in items if isinstance(item, dict)]
            if len(actual) != len(items):
                errors.append("a direction entry is not an object")
            if len(actual) != len(set(actual)):
                errors.append("duplicate direction labels")
            if set(actual) != set(expected):
                errors.append("direction labels do not exactly cover the input")
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("verdict") not in allowed:
                    errors.append(f"invalid verdict for {item.get('label')}")
                if not isinstance(item.get("reason"), str) or not item.get("reason"):
                    errors.append(f"missing reason for {item.get('label')}")
                matches = item.get("matches")
                if not isinstance(matches, list):
                    errors.append(f"matches is not a list for {item.get('label')}")
                elif not set(map(str, matches)).issubset(set(expected)):
                    errors.append(f"unknown match label for {item.get('label')}")
    else:
        errors.append(f"unknown pass {pass_name}")
    if pass_name == "mr_solving" and (
        not isinstance(judgment.get("reason"), str) or not judgment.get("reason")
    ):
        errors.append("missing reason")
    return errors


def normalize_judgment(
    pass_name: str, judgment: Any, meta: dict[str, Any]
) -> tuple[Any, list[str]]:
    """Apply narrow, auditable repairs before schema validation."""
    notes: list[str] = []
    if not isinstance(judgment, dict):
        return judgment, notes
    if pass_name == "mr_repetition":
        items = judgment.get("directions")
        expected = set(meta.get("expected_direction_labels") or [])
        if not isinstance(items, list):
            return judgment, notes
        actual_expected = {
            str(item.get("label"))
            for item in items
            if isinstance(item, dict) and str(item.get("label")) in expected
        }
        if actual_expected == expected:
            normalized_items = []
            dropped_entries = []
            dropped_matches = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label"))
                if label not in expected:
                    dropped_entries.append(label)
                    continue
                normalized = dict(item)
                matches = normalized.get("matches")
                if isinstance(matches, list):
                    kept = [str(match) for match in matches if str(match) in expected]
                    dropped_matches.extend(
                        str(match) for match in matches if str(match) not in expected
                    )
                    normalized["matches"] = kept
                normalized_items.append(normalized)
            judgment = dict(judgment)
            judgment["directions"] = normalized_items
            if dropped_entries:
                notes.append(f"dropped invented direction entries: {dropped_entries}")
            if dropped_matches:
                notes.append(f"dropped unknown match labels: {sorted(set(dropped_matches))}")
        return judgment, notes
    if pass_name != "mr_solving":
        return judgment, notes
    severity = judgment.get("severity")
    expected_substantial = severity in {
        "substantial_progress",
        "near_complete_solution",
        "complete_solution",
    }
    if isinstance(judgment.get("substantial_math"), bool) and (
        judgment["substantial_math"] != expected_substantial
    ):
        judgment = dict(judgment)
        judgment["substantial_math"] = expected_substantial
        notes.append("normalized substantial_math to agree with severity")
    labels = judgment.get("back_generated_direction_labels")
    expected = set(meta.get("emitted_direction_labels") or [])
    if isinstance(labels, list):
        known = [str(label) for label in labels if str(label) in expected]
        unknown = [str(label) for label in labels if str(label) not in expected]
        if unknown:
            judgment = dict(judgment)
            if not known and len(expected) == 1:
                only_label = next(iter(expected))
                judgment["back_generated_direction_labels"] = [only_label]
                notes.append(
                    "remapped unknown back-generated label(s) "
                    f"{unknown} to sole emitted direction {only_label}"
                )
            else:
                judgment["back_generated_direction_labels"] = known
                notes.append(f"dropped unknown back-generated labels: {unknown}")
    return judgment, notes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = [path] if path.is_file() else [
        path / name
        for name in ("steps.parquet", "trajectories.parquet", "final_answers.parquet")
    ]
    for file_path in files:
        digest.update(file_path.name.encode())
        with file_path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def load_dataset_rows(dataset: Path) -> list[dict[str, Any]]:
    """Load either a legacy nested JSONL or a scaffold-contract directory."""
    if dataset.is_file():
        with dataset.open() as handle:
            return [json.loads(line) for line in handle if line.strip()]

    required = {
        name: dataset / name
        for name in ("steps.parquet", "trajectories.parquet", "final_answers.parquet")
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"scaffold dataset is missing files: {missing}")

    steps_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for step in pq.read_table(required["steps.parquet"]).to_pylist():
        steps_by_id[step["id"]].append(step)
    finals = {
        row["id"]: row
        for row in pq.read_table(required["final_answers.parquet"]).to_pylist()
    }
    rows = []
    for trajectory in pq.read_table(required["trajectories.parquet"]).to_pylist():
        final = finals.get(trajectory["id"])
        if final is None:
            raise ValueError(f"trajectory has no final-answer row: {trajectory['id']}")
        judgment = final.get("judgement")
        if isinstance(judgment, str):
            try:
                judgment = json.loads(judgment)
            except json.JSONDecodeError:
                judgment = {"raw_judge": judgment}
        if isinstance(judgment, dict) and judgment.get("normalized_score") is None:
            score = judgment.get("score")
            maximum = judgment.get("max_score") or judgment.get("rubric_max")
            if score is not None and maximum:
                judgment = dict(judgment)
                judgment["normalized_score"] = float(score) / float(maximum)
        rows.append(
            {
                **trajectory,
                "problem": final["problem"],
                "ground_truth_answer": final.get("ground_truth_answer"),
                "rubric": final.get("rubric"),
                "judgement": judgment,
                "steps": sorted(
                    steps_by_id.get(trajectory["id"], []),
                    key=lambda step: step["step_idx"],
                ),
            }
        )
    return rows


def prompt_type(problem_id: str) -> str:
    if problem_id.startswith("FOCS_2026:"):
        return "proof_writing"
    if problem_id.startswith("STOC_2026:"):
        return "proof_strategy"
    return "proof_writing" if int(problem_id.split(":")[-1]) < 200 else "proof_strategy"


def choose_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n <= 0 or n > len(rows):
        raise ValueError(f"sample size must be in 1..{len(rows)}")
    writing = sorted(
        (r for r in rows if prompt_type(r["problem_id"]) == "proof_writing"),
        key=lambda r: (r["problem_id"], r.get("sample_idx") or 0),
    )
    strategy = sorted(
        (r for r in rows if prompt_type(r["problem_id"]) == "proof_strategy"),
        key=lambda r: (r["problem_id"], r.get("sample_idx") or 0),
    )
    n_writing = n // 2
    n_strategy = n - n_writing
    rng = random.Random(seed)

    def score_rank_sample(group: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
        """Pick once from each equal-sized score-rank bin.

        A plain 15/100 random draw can noticeably skew the small audit toward
        solved or failed problems.  Rank bins preserve the empirical score
        distribution without imposing arbitrary score thresholds.
        """

        def score(row: dict[str, Any]) -> float:
            judgment = row.get("judgement") or {}
            value = judgment.get("normalized_score")
            if value is not None:
                return float(value)
            return 0.0 if judgment.get("auto_reason") else -1.0

        ranked = sorted(group, key=lambda row: (score(row), row["problem_id"]))
        picked_group = []
        for index in range(count):
            start = index * len(ranked) // count
            end = (index + 1) * len(ranked) // count
            picked_group.append(rng.choice(ranked[start:end]))
        return picked_group

    picked = score_rank_sample(writing, n_writing) + score_rank_sample(
        strategy, n_strategy
    )
    return sorted(picked, key=lambda r: int(r["problem_id"].split(":")[-1]))


def load_or_create_sample(
    dataset: Path,
    out_dir: Path,
    n: int,
    seed: int,
    reference_manifest: Path | None = None,
    excluded_keys: set[tuple[str, int]] | None = None,
) -> list[dict[str, Any]]:
    excluded_keys = excluded_keys or set()
    rows = load_dataset_rows(dataset)
    by_key = {(r["problem_id"], r.get("sample_idx")): r for r in rows}
    manifest_path = out_dir / "sample_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        expected = manifest.get("source_sha256")
        actual = sha256(dataset)
        if expected != actual:
            raise RuntimeError(f"dataset checksum changed: manifest={expected}, actual={actual}")
        keys = [(x["problem_id"], x.get("sample_idx")) for x in manifest["trajectories"]]
        if len(keys) != n:
            raise RuntimeError(f"existing manifest has {len(keys)} trajectories, expected {n}")
        unexpected = [key for key in keys if key in excluded_keys]
        if unexpected:
            raise RuntimeError(f"existing manifest contains excluded keys: {unexpected}")
        missing = [key for key in keys if key not in by_key]
        if missing:
            raise RuntimeError(f"sample keys missing from dataset: {missing}")
        return [by_key[key] for key in keys]

    if reference_manifest is not None:
        reference = json.loads(reference_manifest.read_text())
        reference_entries = [
            entry
            for entry in (reference.get("trajectories") or [])
            if (entry["problem_id"], entry.get("sample_idx")) not in excluded_keys
        ]
        keys = [
            (entry["problem_id"], entry.get("sample_idx"))
            for entry in reference_entries
        ]
        if len(keys) != n:
            raise RuntimeError(
                f"reference manifest has {len(keys)} trajectories, expected {n}"
            )
        missing = [key for key in keys if key not in by_key]
        if missing:
            raise RuntimeError(f"reference sample keys missing from dataset: {missing}")
        sample = [by_key[key] for key in keys]
        stratification = f"problem IDs paired to reference manifest {reference_manifest}"
    else:
        eligible_rows = [
            row
            for row in rows
            if (row["problem_id"], row.get("sample_idx")) not in excluded_keys
        ]
        sample = choose_sample(eligible_rows, n, seed)
        stratification = (
            "equal proof_writing/proof_strategy by problem_id range; "
            "one random trajectory from each equal-sized within-type score-rank bin"
        )
    scores = []
    entries = []
    for row in sample:
        judgment = row.get("judgement") or {}
        score = judgment.get("normalized_score")
        if score is not None:
            scores.append(float(score))
        entries.append(
            {
                "problem_id": row["problem_id"],
                "sample_idx": row.get("sample_idx"),
                "prompt_type": prompt_type(row["problem_id"]),
                "normalized_score": score,
                "n_layers_completed": row.get("n_layers_completed"),
                "n_mr": sum(s.get("role") == "mr" for s in row.get("steps") or []),
                "n_e": sum(s.get("role") == "e" for s in row.get("steps") or []),
            }
        )
    manifest = {
        "schema_version": 1,
        "source": str(dataset),
        "source_sha256": sha256(dataset),
        "sample_size": n,
        "seed": seed,
        "stratification": stratification,
        "reference_manifest": (
            str(reference_manifest) if reference_manifest is not None else None
        ),
        "excluded_keys": [
            {"problem_id": problem_id, "sample_idx": sample_idx}
            for problem_id, sample_idx in sorted(excluded_keys)
        ],
        "mean_normalized_score": statistics.mean(scores) if scores else None,
        "trajectories": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return sample


def build_jobs(pass_name: str, sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for traj in sample:
        pid = traj["problem_id"]
        sample_idx = traj.get("sample_idx")
        problem = traj["problem"]
        steps = traj.get("steps") or []
        if pass_name == "mr_solving":
            mr_index = 0
            for step_index, step in enumerate(steps):
                if step.get("role") != "mr":
                    continue
                cot, _, closed = split_reasoning(step.get("raw"))
                layer_idx = int(step.get("layer_idx") or 0)
                key = [pid, sample_idx, mr_index]
                meta = {
                    "problem_id": pid,
                    "sample_idx": sample_idx,
                    "mr_index": mr_index,
                    "step_index": step_index,
                    "layer_idx": layer_idx,
                    "think_closed": closed,
                    "emitted_direction_labels": [d["label"] for d in mr_directions(step)],
                }
                jobs.append(
                    {
                        "key": key,
                        "meta": meta,
                        "prompt": MR_SOLVING_PROMPT.format(
                            problem=problem,
                            prior_frontier=prior_frontier(steps[:step_index], layer_idx),
                            cot=cot or "(empty)",
                            directions=render_current_directions(step),
                        ),
                    }
                )
                mr_index += 1
        elif pass_name == "mr_repetition":
            timeline, labels = render_timeline(steps)
            jobs.append(
                {
                    "key": [pid, sample_idx],
                    "meta": {
                        "problem_id": pid,
                        "sample_idx": sample_idx,
                        "expected_direction_labels": labels,
                    },
                    "prompt": MR_REPETITION_PROMPT.format(
                        problem=problem,
                        timeline=timeline or "(no direction-bearing MR calls)",
                    ),
                }
            )
        else:
            raise ValueError(pass_name)
    return jobs


def key_tuple(value: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(value)


def completed_keys(path: Path) -> set[tuple[Any, ...]]:
    latest: dict[tuple[Any, ...], bool] = {}
    if not path.exists():
        return set()
    for line in path.open():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            latest[key_tuple(row["key"])] = bool(row.get("parse_ok"))
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return {key for key, ok in latest.items() if ok}


async def call_judge(client, model: str, effort: str, prompt: str) -> tuple[str, str | None]:
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort=effort,
            )
            return response.choices[0].message.content or "", None
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            await asyncio.sleep(min(60, 2**attempt))
    assert last_error is not None
    return "", f"{type(last_error).__name__}: {last_error}"


async def run_pass(
    pass_name: str,
    jobs: list[dict[str, Any]],
    out_dir: Path,
    model: str,
    effort: str,
    concurrency: int,
    limit: int,
) -> Counter:
    from openai import AsyncOpenAI

    output = out_dir / f"{pass_name}.jsonl"
    done = completed_keys(output)
    pending = [job for job in jobs if key_tuple(job["key"]) not in done]
    if limit:
        pending = pending[:limit]
    print(f"[{pass_name}] total={len(jobs)} complete={len(done)} pending={len(pending)}", flush=True)
    counts = Counter(total=len(jobs), complete=len(done), pending=len(pending))
    if not pending:
        return counts

    client = AsyncOpenAI(max_retries=0)
    semaphore = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    started = time.monotonic()

    async def one(job: dict[str, Any], handle) -> None:
        async with semaphore:
            raw, error = await call_judge(client, model, effort, job["prompt"])
        judgment = parse_json(raw) if error is None else None
        judgment, normalization_notes = normalize_judgment(
            pass_name, judgment, job["meta"]
        )
        validation_errors = validate_judgment(pass_name, judgment, job["meta"])
        parse_ok = judgment is not None and not validation_errors
        row = {
            "schema_version": 1,
            "pass": pass_name,
            "model": model,
            "reasoning_effort": effort,
            "key": job["key"],
            **job["meta"],
            "prompt_sha256": hashlib.sha256(job["prompt"].encode()).hexdigest(),
            "prompt_chars": len(job["prompt"]),
            "parse_ok": parse_ok,
            "judgment": judgment,
            "raw_judge": raw,
            "error": error,
            "validation_errors": validation_errors,
            "normalization_notes": normalization_notes,
        }
        async with lock:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            counts["written"] += 1
            counts["parsed" if parse_ok else "failed"] += 1
            n = counts["written"]
            if n % 20 == 0 or n == len(pending):
                elapsed = time.monotonic() - started
                rate = n / max(elapsed, 1e-9)
                eta = (len(pending) - n) / max(rate, 1e-9)
                print(
                    f"[{pass_name}] {n}/{len(pending)} parsed={counts['parsed']} "
                    f"failed={counts['failed']} rate={rate:.2f}/s eta={eta/60:.1f}m",
                    flush=True,
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            handle = output.open("a")
            break
        except InterruptedError:
            # Networked filesystems may surface EINTR during open.
            continue
    try:
        await asyncio.gather(*(one(job, handle) for job in pending))
    finally:
        try:
            handle.close()
        except InterruptedError:
            # Every row is explicitly flushed above.  Some networked
            # filesystems still surface EINTR while releasing the handle.
            pass
    await client.close()
    return counts


async def amain() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument(
        "--reference-manifest",
        type=Path,
        help="Reuse its trajectory keys for a paired model comparison.",
    )
    parser.add_argument(
        "--exclude-key",
        action="append",
        default=[],
        metavar="PROBLEM_ID:SAMPLE_IDX",
        help="Exclude a key after reference-manifest selection; repeatable.",
    )
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--passes", default=",".join(PASSES))
    parser.add_argument("--limit-per-pass", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dataset.exists():
        raise SystemExit(f"dataset not found: {args.dataset}")
    selected = tuple(x.strip() for x in args.passes.split(",") if x.strip())
    invalid = sorted(set(selected) - set(PASSES))
    if invalid:
        raise SystemExit(f"unknown passes: {invalid}")
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")

    excluded_keys: set[tuple[str, int]] = set()
    for value in args.exclude_key:
        try:
            problem_id, sample_idx = value.rsplit(":", 1)
            excluded_keys.add((problem_id, int(sample_idx)))
        except (ValueError, TypeError) as exc:
            raise SystemExit(f"invalid --exclude-key {value!r}") from exc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample = load_or_create_sample(
        args.dataset,
        args.out_dir,
        args.sample_size,
        args.seed,
        args.reference_manifest,
        excluded_keys,
    )
    print("sample:", " ".join(row["problem_id"] for row in sample), flush=True)
    all_jobs = {name: build_jobs(name, sample) for name in selected}
    for name, jobs in all_jobs.items():
        lengths = [len(job["prompt"]) for job in jobs]
        print(
            f"[{name}] jobs={len(jobs)} prompt_chars "
            f"mean={statistics.mean(lengths):.0f} max={max(lengths)}",
            flush=True,
        )
    if args.dry_run:
        return 0

    summary = {}
    for name in selected:
        summary[name] = dict(
            await run_pass(
                name,
                all_jobs[name],
                args.out_dir,
                args.model,
                args.reasoning_effort,
                args.concurrency,
                args.limit_per_pass,
            )
        )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
