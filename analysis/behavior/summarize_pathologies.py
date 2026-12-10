#!/usr/bin/env python3
"""Aggregate the two reasoning-orchestration pathology judge passes.

The judge files are append-only and may contain failed attempts followed by a
successful retry.  This script keeps the latest valid row for every key and
asserts that the sampled trajectory manifest is completely covered.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Hashable


MR_SUBSTANTIAL = {
    "substantial_progress",
    "near_complete_solution",
    "complete_solution",
}
MR_SOLUTION_LIKE = {"near_complete_solution", "complete_solution"}
REDUNDANT = {"redundant_prior", "redundant_sibling", "redundant_both"}


def latest_valid(path: Path) -> list[dict[str, Any]]:
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    for line in path.open():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            # Append-only judge files can retain a torn line if a networked
            # filesystem write is interrupted.  Such a line cannot cover a
            # key and is safe to ignore; the pipeline will retry the key.
            continue
        if not isinstance(row, dict):
            continue
        if row.get("parse_ok"):
            rows[tuple(row["key"])] = row
    return list(rows.values())


def interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [
        ordered[round(0.025 * (len(ordered) - 1))],
        ordered[round(0.975 * (len(ordered) - 1))],
    ]


def cluster_bootstrap(
    rows: list[dict[str, Any]],
    cluster_keys: list[Hashable],
    numerator: Callable[[dict[str, Any]], bool],
    denominator: Callable[[dict[str, Any]], bool] = lambda row: True,
    seed: int = 20260913,
    iterations: int = 20_000,
) -> list[float]:
    by_cluster: dict[Hashable, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cluster[(row["problem_id"], row.get("sample_idx"))].append(row)
    rng = random.Random(seed)
    values = []
    for _ in range(iterations):
        sampled = [rng.choice(cluster_keys) for _ in cluster_keys]
        num = den = 0
        for cluster_key in sampled:
            for row in by_cluster[cluster_key]:
                if denominator(row):
                    den += 1
                    num += bool(numerator(row))
        if den:
            values.append(num / den)
    return interval(values)


def trajectory_bootstrap(
    flags: dict[Hashable, bool], seed: int = 20260913, iterations: int = 20_000
) -> list[float]:
    trajectory_keys = sorted(flags)
    rng = random.Random(seed)
    values = []
    for _ in range(iterations):
        sample = [rng.choice(trajectory_keys) for _ in trajectory_keys]
        values.append(sum(flags[key] for key in sample) / len(sample))
    return interval(values)


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.dir / "sample_manifest.json").read_text())
    entries = manifest["trajectories"]
    problem_ids = [entry["problem_id"] for entry in entries]
    trajectory_keys = [
        (entry["problem_id"], entry.get("sample_idx")) for entry in entries
    ]
    metadata = {
        (entry["problem_id"], entry.get("sample_idx")): entry for entry in entries
    }
    mr = latest_valid(args.dir / "mr_solving.jsonl")
    repetitions = latest_valid(args.dir / "mr_repetition.jsonl")

    expected_mr = sum(entry["n_mr"] for entry in entries)
    if (len(mr), len(repetitions)) != (
        expected_mr,
        len(entries),
    ):
        raise SystemExit(
            "incomplete valid coverage: "
            f"orchestration calls {len(mr)}/{expected_mr}, "
            f"repetition {len(repetitions)}/{len(entries)}"
        )

    direction_rows = [
        {
            "problem_id": row["problem_id"],
            "sample_idx": row.get("sample_idx"),
            **item,
        }
        for row in repetitions
        for item in row["judgment"]["directions"]
    ]
    mr_substantial_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["judgment"]["severity"] in MR_SUBSTANTIAL
            for row in mr
        )
        for key in trajectory_keys
    }
    mr_solution_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["judgment"]["severity"] in MR_SOLUTION_LIKE
            for row in mr
        )
        for key in trajectory_keys
    }
    mr_clear_back_generation_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["judgment"]["back_generation"] == "clear"
            for row in mr
        )
        for key in trajectory_keys
    }
    mr_any_back_generation_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["judgment"]["back_generation"] in {"possible", "clear"}
            for row in mr
        )
        for key in trajectory_keys
    }
    mr_substantial_clear_back_generation_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["judgment"]["severity"] in MR_SUBSTANTIAL
            and row["judgment"]["back_generation"] == "clear"
            for row in mr
        )
        for key in trajectory_keys
    }
    repetition_flags = {
        key: any(
            (row["problem_id"], row.get("sample_idx")) == key
            and row["verdict"] in REDUNDANT
            for row in direction_rows
        )
        for key in trajectory_keys
    }
    mr_substantial_count = sum(
        row["judgment"]["severity"] in MR_SUBSTANTIAL for row in mr
    )
    mr_solution_count = sum(
        row["judgment"]["severity"] in MR_SOLUTION_LIKE for row in mr
    )
    noncontrol_directions = [
        row for row in direction_rows if row["verdict"] != "control"
    ]
    repeat_count = sum(row["verdict"] in REDUNDANT for row in noncontrol_directions)
    summary: dict[str, Any] = {
        "sample": {
            "trajectories": len(entries),
            "prompt_types": dict(Counter(entry["prompt_type"] for entry in entries)),
            "mean_normalized_score": manifest["mean_normalized_score"],
            "mean_layers": statistics.mean(
                entry["n_layers_completed"] for entry in entries
            ),
            "problem_ids": problem_ids,
        },
        "mr_solving": {
            "calls": len(mr),
            "severity": dict(Counter(row["judgment"]["severity"] for row in mr)),
            "substantial_calls": {
                **rate(mr_substantial_count, len(mr)),
                "cluster_bootstrap_95": cluster_bootstrap(
                    mr,
                    trajectory_keys,
                    lambda row: row["judgment"]["severity"] in MR_SUBSTANTIAL,
                ),
            },
            "solution_like_calls": rate(mr_solution_count, len(mr)),
            "trajectories_with_substantial_mr": {
                **rate(sum(mr_substantial_flags.values()), len(trajectory_keys)),
                "bootstrap_95": trajectory_bootstrap(mr_substantial_flags),
            },
            "trajectories_with_solution_like_mr": rate(
                sum(mr_solution_flags.values()), len(trajectory_keys)
            ),
            "back_generation": dict(
                Counter(row["judgment"]["back_generation"] for row in mr)
            ),
            "back_generation_by_severity": {
                severity: dict(
                    Counter(
                        row["judgment"]["back_generation"]
                        for row in mr
                        if row["judgment"]["severity"] == severity
                    )
                )
                for severity in (
                    "planning_only",
                    "local_math",
                    "substantial_progress",
                    "near_complete_solution",
                    "complete_solution",
                )
            },
            "back_generated_direction_labels": sum(
                len(row["judgment"]["back_generated_direction_labels"])
                for row in mr
            ),
            "trajectories_with_clear_back_generation": rate(
                sum(mr_clear_back_generation_flags.values()), len(trajectory_keys)
            ),
            "trajectories_with_possible_or_clear_back_generation": rate(
                sum(mr_any_back_generation_flags.values()), len(trajectory_keys)
            ),
            "trajectories_with_substantial_clear_back_generation": rate(
                sum(mr_substantial_clear_back_generation_flags.values()),
                len(trajectory_keys),
            ),
            "substantial_with_clear_back_generation": rate(
                sum(
                    row["judgment"]["severity"] in MR_SUBSTANTIAL
                    and row["judgment"]["back_generation"] == "clear"
                    for row in mr
                ),
                mr_substantial_count,
            ),
            "substantial_by_prompt_type": {
                prompt_type: rate(
                    sum(
                        row["judgment"]["severity"] in MR_SUBSTANTIAL
                        for row in mr
                        if metadata[(row["problem_id"], row.get("sample_idx"))]["prompt_type"]
                        == prompt_type
                    ),
                    sum(
                        metadata[(row["problem_id"], row.get("sample_idx"))]["prompt_type"]
                        == prompt_type
                        for row in mr
                    ),
                )
                for prompt_type in ("proof_writing", "proof_strategy")
            },
            "by_layer": {},
        },
        "mr_repetition": {
            "directions": len(direction_rows),
            "noncontrol_directions": len(noncontrol_directions),
            "verdicts": dict(Counter(row["verdict"] for row in direction_rows)),
            "redundant_directions": {
                **rate(repeat_count, len(noncontrol_directions)),
                "cluster_bootstrap_95": cluster_bootstrap(
                    direction_rows,
                    trajectory_keys,
                    lambda row: row["verdict"] in REDUNDANT,
                    lambda row: row["verdict"] != "control",
                ),
            },
            "trajectories_with_repeat": {
                **rate(sum(repetition_flags.values()), len(trajectory_keys)),
                "bootstrap_95": trajectory_bootstrap(repetition_flags),
            },
            "by_layer": {},
        },
        "trajectory_overlap": {
            "mr_and_repeat": sum(
                mr_substantial_flags[key] and repetition_flags[key]
                for key in trajectory_keys
            ),
            "neither": sum(
                not mr_substantial_flags[key] and not repetition_flags[key]
                for key in trajectory_keys
            ),
        },
    }

    by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in direction_rows:
        match = str(row["label"])
        layer = int(match[:-1]) if match[-1:].isalpha() else int(match.split("#")[0])
        by_layer[layer].append(row)
    for layer, rows in sorted(by_layer.items()):
        eligible = [row for row in rows if row["verdict"] != "control"]
        summary["mr_repetition"]["by_layer"][str(layer)] = rate(
            sum(row["verdict"] in REDUNDANT for row in eligible), len(eligible)
        )

    mr_by_layer: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in mr:
        mr_by_layer[int(row["layer_idx"])].append(row)
    for layer, rows in sorted(mr_by_layer.items()):
        summary["mr_solving"]["by_layer"][str(layer)] = {
            "substantial": rate(
                sum(row["judgment"]["severity"] in MR_SUBSTANTIAL for row in rows),
                len(rows),
            ),
            "solution_like": rate(
                sum(row["judgment"]["severity"] in MR_SOLUTION_LIKE for row in rows),
                len(rows),
            ),
        }

    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
