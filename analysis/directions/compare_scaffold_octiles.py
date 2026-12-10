#!/usr/bin/env python3
"""Compare paired base-CoT and scaffold-execution direction roles by octile.

The scaffold cohort defines the problem IDs.  The base cohort is restricted to
those same IDs, so differences are not confounded by the pilot's problem mix.
Samples need not have the same index because the two datasets contain different
rollouts; the unit of pairing is the problem.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .octile_schema import OctileEventGraph


ROLES = ("new_approach", "continuation", "verification")


def _load(root: Path) -> list[OctileEventGraph]:
    return [
        OctileEventGraph.model_validate_json(path.read_text())
        for path in sorted((root / "graphs").glob("*.json"))
    ]


def _role_share(graphs: list[OctileEventGraph], octile: int) -> dict[str, float]:
    per_trace = []
    for graph in graphs:
        directions = graph.octiles[octile - 1].annotation.directions
        total = len(directions)
        counts = Counter(direction.role for direction in directions)
        per_trace.append(
            {
                role: (100.0 * counts[role] / total) if total else 0.0
                for role in ROLES
            }
        )
    return {
        role: statistics.fmean(share[role] for share in per_trace)
        for role in ROLES
    }


def compare(base_root: Path, scaffold_root: Path) -> dict[str, Any]:
    scaffold = _load(scaffold_root)
    problem_ids = {graph.metadata.problem_id for graph in scaffold}
    base = [graph for graph in _load(base_root) if graph.metadata.problem_id in problem_ids]

    base_ids = {graph.metadata.problem_id for graph in base}
    if len(scaffold) != len(problem_ids):
        raise ValueError("scaffold cohort must contain one graph per problem")
    if base_ids != problem_ids or len(base) != len(problem_ids):
        missing = sorted(problem_ids - base_ids)
        raise ValueError(f"base cohort is not one-to-one with scaffold cohort; missing={missing}")

    segments = {len(graph.octiles) for graph in base + scaffold}
    if len(segments) != 1:
        raise ValueError(f"base and scaffold graphs use different segment counts: {sorted(segments)}")
    rows = []
    for octile in range(1, segments.pop() + 1):
        base_share = _role_share(base, octile)
        scaffold_share = _role_share(scaffold, octile)
        rows.append(
            {
                "octile": octile,
                "base": base_share,
                "scaffold": scaffold_share,
                "base_new_directions": base_share["new_approach"],
                "scaffold_new_directions": scaffold_share["new_approach"],
            }
        )

    return {
        "base_root": str(base_root),
        "scaffold_root": str(scaffold_root),
        "problem_ids": sorted(problem_ids),
        "counts": {
            "paired_problems": len(problem_ids),
            "base_reasoning_tokens": sum(g.metadata.reasoning_tokens for g in base),
            "scaffold_reasoning_tokens": sum(
                g.metadata.reasoning_tokens for g in scaffold
            ),
            "base_events": sum(len(g.nodes) for g in base),
            "scaffold_events": sum(len(g.nodes) for g in scaffold),
        },
        "by_octile": rows,
    }


def report(data: dict[str, Any]) -> str:
    counts = data["counts"]
    lines = [
        "# Paired base-CoT vs scaffold-execution octile comparison",
        "",
        f"This comparison covers {counts['paired_problems']} matched problems. Each value is the mean per-trace share of annotated high-level directions in each role (`new_approach`, `continuation`, `verification`).",
        "",
        "| Octile | Base new directions | Scaffold new directions | Base continuation | Scaffold continuation | Base verification | Scaffold verification |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["by_octile"]:
        base = row["base"]
        scaffold = row["scaffold"]
        lines.append(
            f"| {row['octile']} | {row['base_new_directions']:.1f}% | "
            f"{row['scaffold_new_directions']:.1f}% | "
            f"{base['continuation']:.1f}% | {scaffold['continuation']:.1f}% | "
            f"{base['verification']:.1f}% | {scaffold['verification']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Volume (secondary; role shares are the primary comparison)",
            "",
            "| Cohort | Reasoning tokens | Annotated directions |",
            "|---|---:|---:|",
            f"| Base CoT | {counts['base_reasoning_tokens']:,} | {counts['base_events']:,} |",
            f"| Scaffold execution CoT | {counts['scaffold_reasoning_tokens']:,} | {counts['scaffold_events']:,} |",
            "",
            "Scaffold streams concatenate execution private CoTs in layer/sibling order. MR, FA, summaries, and assigned direction text are excluded. Execution-boundary markers mark new model calls; they are not reasoning directions.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--scaffold-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or args.scaffold_dir / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    data = compare(args.base_dir, args.scaffold_dir)
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "report.md").write_text(report(data))
    print(json.dumps(data["counts"], indent=2))


if __name__ == "__main__":
    main()
