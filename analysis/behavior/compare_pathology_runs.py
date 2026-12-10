#!/usr/bin/env python3
"""Compare two pathology audits on the same trajectory IDs.

The comparison preserves trajectory-level pairing when bootstrapping. This is
important because calls within a scaffold trajectory are not independent and
the models can produce different numbers of orchestration calls per trajectory.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

try:
    from .summarize_pathologies import (
        MR_SOLUTION_LIKE,
        MR_SUBSTANTIAL,
        REDUNDANT,
        interval,
        latest_valid,
        rate,
    )
except ImportError:
    from summarize_pathologies import (
        MR_SOLUTION_LIKE,
        MR_SUBSTANTIAL,
        REDUNDANT,
        interval,
        latest_valid,
        rate,
    )


Row = dict[str, Any]
Predicate = Callable[[Row], bool]


def bootstrap_mean(
    values: dict[str, float],
    problem_ids: list[str],
    rng: random.Random,
    iterations: int,
) -> list[float]:
    draws = []
    for _ in range(iterations):
        sample = [rng.choice(problem_ids) for _ in problem_ids]
        draws.append(statistics.mean(values[problem_id] for problem_id in sample))
    return interval(draws)


def paired_metric(
    base_rows: list[Row],
    comparison_rows: list[Row],
    problem_ids: list[str],
    positive: Predicate,
    eligible: Predicate = lambda row: True,
    seed: int = 20260913,
    iterations: int = 20_000,
) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[Row]]] = {
        "base": defaultdict(list),
        "comparison": defaultdict(list),
    }
    for name, rows in (("base", base_rows), ("comparison", comparison_rows)):
        for row in rows:
            if eligible(row):
                grouped[name][row["problem_id"]].append(row)

    counts: dict[str, dict[str, tuple[int, int]]] = {"base": {}, "comparison": {}}
    for name in counts:
        for problem_id in problem_ids:
            rows = grouped[name][problem_id]
            counts[name][problem_id] = (sum(positive(row) for row in rows), len(rows))

    pooled: dict[str, dict[str, Any]] = {}
    for name in counts:
        numerator = sum(value[0] for value in counts[name].values())
        denominator = sum(value[1] for value in counts[name].values())
        pooled[name] = rate(numerator, denominator)

    rng = random.Random(seed)
    pooled_differences = []
    for _ in range(iterations):
        sample = [rng.choice(problem_ids) for _ in problem_ids]
        totals = {}
        for name in counts:
            numerator = sum(counts[name][problem_id][0] for problem_id in sample)
            denominator = sum(counts[name][problem_id][1] for problem_id in sample)
            totals[name] = numerator / denominator
        pooled_differences.append(totals["comparison"] - totals["base"])

    flags = {
        name: {
            problem_id: counts[name][problem_id][0] > 0 for problem_id in problem_ids
        }
        for name in counts
    }
    contingency = {
        "neither": sum(not flags["base"][p] and not flags["comparison"][p] for p in problem_ids),
        "base_only": sum(flags["base"][p] and not flags["comparison"][p] for p in problem_ids),
        "comparison_only": sum(not flags["base"][p] and flags["comparison"][p] for p in problem_ids),
        "both": sum(flags["base"][p] and flags["comparison"][p] for p in problem_ids),
    }
    prevalence = {
        name: rate(sum(flags[name].values()), len(problem_ids)) for name in flags
    }
    prevalence_differences = {
        problem_id: float(flags["comparison"][problem_id])
        - float(flags["base"][problem_id])
        for problem_id in problem_ids
    }
    event_count_differences = {
        problem_id: counts["comparison"][problem_id][0]
        - counts["base"][problem_id][0]
        for problem_id in problem_ids
    }
    macro_rate_differences = {
        problem_id: counts["comparison"][problem_id][0]
        / counts["comparison"][problem_id][1]
        - counts["base"][problem_id][0] / counts["base"][problem_id][1]
        for problem_id in problem_ids
        if counts["base"][problem_id][1] and counts["comparison"][problem_id][1]
    }

    return {
        "pooled_call_or_direction_rate": {
            **pooled,
            "difference": pooled["comparison"]["rate"] - pooled["base"]["rate"],
            "paired_cluster_bootstrap_difference_95": interval(pooled_differences),
        },
        "trajectory_prevalence": {
            **prevalence,
            "difference": prevalence["comparison"]["rate"]
            - prevalence["base"]["rate"],
            "paired_bootstrap_difference_95": bootstrap_mean(
                prevalence_differences,
                problem_ids,
                random.Random(seed + 1),
                iterations,
            ),
            "paired_contingency": contingency,
        },
        "events_per_trajectory": {
            "base_mean": statistics.mean(
                counts["base"][problem_id][0] for problem_id in problem_ids
            ),
            "comparison_mean": statistics.mean(
                counts["comparison"][problem_id][0] for problem_id in problem_ids
            ),
            "mean_paired_difference": statistics.mean(event_count_differences.values()),
            "paired_bootstrap_difference_95": bootstrap_mean(
                event_count_differences,
                problem_ids,
                random.Random(seed + 2),
                iterations,
            ),
        },
        "within_trajectory_macro_rate_difference": {
            "mean_paired_difference": statistics.mean(macro_rate_differences.values()),
            "paired_bootstrap_difference_95": bootstrap_mean(
                macro_rate_differences,
                sorted(macro_rate_differences),
                random.Random(seed + 3),
                iterations,
            ),
        },
    }


def repetition_rows(judgments: list[Row]) -> list[Row]:
    return [
        {
            "problem_id": row["problem_id"],
            "sample_idx": row.get("sample_idx"),
            **direction,
        }
        for row in judgments
        for direction in row["judgment"]["directions"]
    ]


def layer(label: str) -> int:
    return int(label[:-1]) if label[-1:].isalpha() else int(label.split("#")[0])


def layer_rates(rows: list[Row]) -> dict[str, dict[str, Any]]:
    grouped: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        if row["verdict"] != "control":
            grouped[layer(str(row["label"]))].append(row)
    return {
        str(layer_index): rate(
            sum(row["verdict"] in REDUNDANT for row in layer_rows), len(layer_rows)
        )
        for layer_index, layer_rows in sorted(grouped.items())
    }


def call_layer_rates(rows: list[Row], positive: Predicate) -> dict[str, dict[str, Any]]:
    grouped: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[int(row["layer_idx"])].append(row)
    return {
        str(layer_index): rate(sum(positive(row) for row in layer_rows), len(layer_rows))
        for layer_index, layer_rows in sorted(grouped.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--base-name", default="base")
    parser.add_argument("--comparison-name", default="comparison")
    parser.add_argument(
        "--allow-comparison-subset",
        action="store_true",
        help=(
            "Allow the comparison manifest to be an ordered subset of the base "
            "manifest; only shared trajectory keys are analyzed."
        ),
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    manifests = {
        "base": json.loads((args.base_dir / "sample_manifest.json").read_text()),
        "comparison": json.loads(
            (args.comparison_dir / "sample_manifest.json").read_text()
        ),
    }
    ids = {
        name: [
            (entry["problem_id"], entry.get("sample_idx"))
            for entry in manifest["trajectories"]
        ]
        for name, manifest in manifests.items()
    }
    if ids["base"] == ids["comparison"]:
        problem_ids = ids["base"]
    elif args.allow_comparison_subset:
        base_keys = set(ids["base"])
        if not all(key in base_keys for key in ids["comparison"]):
            raise SystemExit("comparison manifest contains keys absent from base")
        problem_ids = ids["comparison"]
    else:
        raise SystemExit("manifests do not contain the same ordered trajectory keys")
    selected_keys = set(problem_ids)
    selected_entries = {
        name: [
            entry
            for entry in manifest["trajectories"]
            if (entry["problem_id"], entry.get("sample_idx")) in selected_keys
        ]
        for name, manifest in manifests.items()
    }

    def add_cluster_key(rows: list[Row]) -> list[Row]:
        for row in rows:
            row["problem_id"] = (row["problem_id"], row.get("sample_idx"))
        return rows

    mr = {
        "base": [
            row
            for row in add_cluster_key(latest_valid(args.base_dir / "mr_solving.jsonl"))
            if row["problem_id"] in selected_keys
        ],
        "comparison": [
            row
            for row in add_cluster_key(
                latest_valid(args.comparison_dir / "mr_solving.jsonl")
            )
            if row["problem_id"] in selected_keys
        ],
    }
    repetition_judgments = {
        "base": [
            row
            for row in add_cluster_key(
                latest_valid(args.base_dir / "mr_repetition.jsonl")
            )
            if row["problem_id"] in selected_keys
        ],
        "comparison": [
            row
            for row in add_cluster_key(
                latest_valid(args.comparison_dir / "mr_repetition.jsonl")
            )
            if row["problem_id"] in selected_keys
        ],
    }
    repetitions = {
        name: repetition_rows(judgments)
        for name, judgments in repetition_judgments.items()
    }
    for name, entries in selected_entries.items():
        expected_mr = sum(entry["n_mr"] for entry in entries)
        observed = (len(mr[name]), len(repetition_judgments[name]))
        expected = (expected_mr, len(entries))
        if observed != expected:
            raise SystemExit(
                f"incomplete {name} coverage: observed orchestration/repetition "
                f"{observed}, expected {expected}"
            )

    result = {
        "models": {"base": args.base_name, "comparison": args.comparison_name},
        "paired_problem_ids": problem_ids,
        "sample": {
            name: {
                "mean_normalized_score": statistics.mean(
                    entry["normalized_score"]
                    for entry in selected_entries[name]
                    if entry.get("normalized_score") is not None
                ),
                "mean_layers": statistics.mean(
                    entry["n_layers_completed"] for entry in selected_entries[name]
                ),
                "mr_calls": sum(entry["n_mr"] for entry in selected_entries[name]),
                "emitted_directions": len(repetitions[name]),
                "trajectories_with_directions": len(
                    {row["problem_id"] for row in repetitions[name]}
                ),
            }
            for name in manifests
        },
        "mr_substantive_solving": paired_metric(
            mr["base"],
            mr["comparison"],
            problem_ids,
            lambda row: row["judgment"]["severity"] in MR_SUBSTANTIAL,
        ),
        "mr_solution_like_solving": paired_metric(
            mr["base"],
            mr["comparison"],
            problem_ids,
            lambda row: row["judgment"]["severity"] in MR_SOLUTION_LIKE,
        ),
        "mr_clear_back_generation": paired_metric(
            mr["base"],
            mr["comparison"],
            problem_ids,
            lambda row: row["judgment"]["back_generation"] == "clear",
        ),
        "mr_possible_or_clear_back_generation": paired_metric(
            mr["base"],
            mr["comparison"],
            problem_ids,
            lambda row: row["judgment"]["back_generation"]
            in {"possible", "clear"},
        ),
        "mr_substantial_clear_back_generation": paired_metric(
            mr["base"],
            mr["comparison"],
            problem_ids,
            lambda row: (
                row["judgment"]["severity"] in MR_SUBSTANTIAL
                and row["judgment"]["back_generation"] == "clear"
            ),
        ),
        "mr_redundant_direction": paired_metric(
            repetitions["base"],
            repetitions["comparison"],
            problem_ids,
            lambda row: row["verdict"] in REDUNDANT,
            lambda row: row["verdict"] != "control",
        ),
        "repetition_by_layer": {
            "base": layer_rates(repetitions["base"]),
            "comparison": layer_rates(repetitions["comparison"]),
        },
        "mr_substantive_solving_by_layer": {
            name: call_layer_rates(
                rows,
                lambda row: row["judgment"]["severity"] in MR_SUBSTANTIAL,
            )
            for name, rows in mr.items()
        },
    }

    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
