#!/usr/bin/env python3
"""Summarize high-level direction roles across equal-token CoT segments (octiles by default)."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .octile_schema import OctileEventGraph


ROLES = ("new_approach", "continuation", "verification")


def _trace_role_share(record: Any) -> dict[str, float]:
    directions = record.annotation.directions
    total = len(directions)
    counts = Counter(direction.role for direction in directions)
    return {
        role: (100.0 * counts[role] / total) if total else 0.0
        for role in ROLES
    }


def summarize(root: Path) -> dict[str, Any]:
    graphs = [
        OctileEventGraph.model_validate_json(path.read_text())
        for path in sorted((root / "graphs").glob("*.json"))
    ]
    num_segments = len(graphs[0].octiles) if graphs else 8
    if any(len(graph.octiles) != num_segments for graph in graphs):
        raise ValueError("graphs in one directory must use the same number of segments")
    rows = []
    for octile in range(1, num_segments + 1):
        records = [graph.octiles[octile - 1] for graph in graphs]
        events = [event for graph in graphs for event in graph.nodes if event.octile == octile]
        counts = Counter(event.role for event in events)
        total = len(events)
        per_trace_shares = [_trace_role_share(record) for record in records]
        mean_share_percent = {
            role: statistics.fmean(share[role] for share in per_trace_shares)
            if per_trace_shares
            else 0.0
            for role in ROLES
        }
        presence = {
            role: sum(
                any(direction.role == role for direction in record.annotation.directions)
                for record in records
            )
            / len(records)
            if records
            else 0.0
            for role in ROLES
        }
        rows.append(
            {
                "octile": octile,
                "traces": len(records),
                "event_count": total,
                "mean_events_per_trace": total / len(records) if records else 0.0,
                "event_counts": dict(counts),
                "event_share": {
                    role: counts[role] / total if total else 0.0 for role in ROLES
                },
                "mean_role_share_percent": mean_share_percent,
                "trace_presence_fraction": presence,
            }
        )
    transition = {source: Counter() for source in ROLES}
    for graph in graphs:
        for left, right in zip(graph.nodes, graph.nodes[1:]):
            transition[left.role][right.role] += 1
    return {
        "root": str(root),
        "chunking": (
            "fixed_token_windows"
            if graphs
            and all(
                "fixed-token" in graph.metadata.prompt_version for graph in graphs
            )
            else "relative_token_octiles"
        ),
        "cohort": (
            "scaffold_execution_cot"
            if graphs
            and all("scaffold-execution" in graph.metadata.prompt_version for graph in graphs)
            else "ordinary_cot"
        ),
        "counts": {
            "graphs": len(graphs),
            "events": sum(len(graph.nodes) for graph in graphs),
            "reasoning_tokens": sum(graph.metadata.reasoning_tokens for graph in graphs),
            "analyzed_tokens": sum(
                record.end_token - record.start_token
                for graph in graphs
                for record in graph.octiles
            ),
        },
        "by_octile": rows,
        "transition_counts": {
            source: dict(counts) for source, counts in transition.items()
        },
    }


def report(summary: dict[str, Any]) -> str:
    cohort = summary.get("cohort", "ordinary_cot")
    fixed = summary.get("chunking") == "fixed_token_windows"
    title = (
        "LOrE scaffold execution-CoT high-level direction roles"
        if cohort == "scaffold_execution_cot"
        else "CoT high-level direction roles across token octiles"
    )
    if fixed:
        title = title.replace("across token octiles", "across fixed token windows")
    unit = "Window" if fixed else "Octile"
    description = (
        "Each trace contributes the same eight consecutive 3,500-token windows "
        "covering its first 28,000 reasoning tokens."
        if fixed
        else f"Each trace is divided into {len(summary['by_octile'])} equal-token reasoning segments."
    )
    lines = [
        f"# {title} ({summary['counts']['graphs']} traces)",
        "",
        f"{description} Percentages below are the mean per-trace share of "
        "annotated high-level directions in each role; every trace contributes "
        f"equally to every {unit.lower()}.",
        "",
        "## Per-trace mean direction share",
        "",
        f"| {unit} | New approach | Continuation | Verification |",
        "|---:|---:|---:|---:|",
    ]
    for row in summary["by_octile"]:
        a = row["mean_role_share_percent"]
        lines.append(
            f"| {row['octile']} | {a['new_approach']:.1f}% | "
            f"{a['continuation']:.1f}% | {a['verification']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Pooled high-level direction composition",
            "",
            f"| {unit} | Directions | Directions / trace | New approach | Continuation | Verification |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["by_octile"]:
        s = row["event_share"]
        lines.append(
            f"| {row['octile']} | {row['event_count']} | {row['mean_events_per_trace']:.2f} | "
            f"{s['new_approach']:.1%} | {s['continuation']:.1%} | "
            f"{s['verification']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Probability a trace segment contains each role",
            "",
            f"| {unit} | New approach | Continuation | Verification |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in summary["by_octile"]:
        p = row["trace_presence_fraction"]
        lines.append(
            f"| {row['octile']} | {p['new_approach']:.1%} | "
            f"{p['continuation']:.1%} | {p['verification']:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.input_dir / "summary"
    output.mkdir(parents=True, exist_ok=True)
    data = summarize(args.input_dir)
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    (output / "report.md").write_text(report(data))
    print(json.dumps(data["counts"], indent=2))


if __name__ == "__main__":
    main()
